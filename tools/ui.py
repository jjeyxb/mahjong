#!/usr/bin/env python
"""開 MIA 的側邊視窗。

四種餵資料的方式:

``--live``
    **真的接上遊戲。** 按下視窗左下角的「開始遊戲」會開一個受控的瀏覽器並開始
    抓封包,同時可以擷取畫面跑 CV,兩條路的結果一起顯示。這是實際使用的模式,
    其餘三種都是為了驗它的某一段。

``--replay <ws.jsonl>``
    把錄下的對局照時間重播 —— 引擎真的在跑,建議是真的算出來的。**不需要開遊戲**,
    所以 UI 隨時可以驗、可以截圖給論文用。

``--session <錄影目錄>``
    把錄下的畫面跑一次 CV,顯示辨識出來的手牌與向聽。驗的是功能 1 那條路。

``--demo``
    塞一組寫死的假資料就停住。純粹用來看版面,不需要任何素材。這是預設。

四種模式都有 **Overlay**(疊在遊戲上的精簡 HUD),開關在側邊視窗的設定頁 ——
它與側邊視窗訂閱同一份狀態,所以重播與示範模式也看得到,截圖不必開遊戲。

用法::

    # 實際使用:按「開始遊戲」開瀏覽器,登入後撥開關就開始給建議
    python tools/ui.py --live --mortal models/mortal_298k.pth

    # 已經有另一個 gt.py 在錄了,只要跟著那個檔案走
    python tools/ui.py --live --tail data/recordings/now/ws.jsonl

    python tools/ui.py --demo
    python tools/ui.py --replay tests/fixtures/real_game_full.jsonl --speed 8
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from collections.abc import Callable

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from mia import i18n
from mia.calibration.canvas import Canvas, CanvasChoice, best_fit
from mia.calibration.manual import HandRoiChoice, TableRectChoice
from mia.capture.base import Frame
from mia.config.models import AppConfig
from mia.engine import AIEngine, DummyEngine, EngineGroup
from mia.engine.styles import StyleChoice, StyleProfile
from mia.features import (
    AdviceSourceChoice,
    DangerSourceChoice,
    RecognitionChoice,
    YoloDeviceChoice,
)
from mia.i18n import tr
from mia.live.runtime import LiveRuntime
from mia.mjai import MjaiEvent
from mia.mjai.handstate import HandTracker
from mia.platforms import WEB, PlatformChoice
from mia.ui.eventlog import EventLog
from mia.ui.icon import app_icon
from mia.ui.identity import apply_identity
from mia.ui.overlay.log import EventLogWindow
from mia.ui.overlay.window import OverlayWindow
from mia.ui.panel.window import PanelWindow, present
from mia.ui.state import UiState
from mia.ui.viewmodel import ViewModel
from mia.utils.appnap import hold_off_app_nap
from mia.utils.geometry import NormRect
from mia.utils.logging import logger, setup_logging
from mia.utils.paths import DATA_DIR, PROJECT_ROOT
from mia.yolo.accel import LocalGpuSetup

#: 瀏覽器設定檔的預設位置 —— **有預設值是刻意的**。
#:
#: 這個旗標本來沒有預設,要自己在命令列補上。結果是「忘了加就每次都要重新
#: 登入」,而那個退化沒有任何症狀可循:程式一切正常,只是雀魂不認得你。
#: 實際使用時沒有人想要一個用完就丟的設定檔,所以預設值該是「留著」,
#: 要乾淨的那一次用 --fresh-profile 明講。
DEFAULT_PROFILE = DATA_DIR / "live" / "chrome-profile"

DEMO_HAND = ("1m", "1m", "2m", "3s", "4m", "5pr", "6m", "8p", "8s", "8s", "9m", "E", "P")

#: 即時模式下多久把郵箱套進 UI 一次(毫秒)。
#:
#: 這是建議到畫面的最後一段,寧可空轉也不要在這裡多等。沒有更新時一輪只是看一下
#: 空的郵箱,而畫面只有在有更新時才重畫,所以轉快不會多花重畫的錢。
PUMP_INTERVAL_MS = 33

#: `--mortal` 指定的那一項在風格選單裡叫什麼。**不寫回 ui_state** ——
#: 下次沒帶旗標啟動時這個名字不存在,記了也對不上。
CLI_STYLE = tr("命令列指定")

#: 規則式引擎在畫面上叫什麼。
#:
#: 程式裡的識別字是 ``baseline``,但那三個字擺在比較欄位上沒有講出任何事情。
#: 它就是向聽分析(同一份 :func:`mia.analysis.suggest_discards`,挑向聽最小、進張最多),
#: 使用者看得懂、也看得出不是模型算的。``DummyEngine`` 的預設名字不動(日誌與測試在用),
#: 只換畫面上的說法。
BASELINE_NAME = tr("向聽分析")


def build_engines(
    args: argparse.Namespace, weights: Sequence[tuple[str, Path | str] | Path | str] = ()
) -> list[AIEngine]:
    """建引擎。**模型排在規則式基準之前。**

    順序就是 ``ViewState.primary`` 的優先序。基準排前面的話,headline 會顯示
    基準的建議、真正的模型被擠到下面那排,而 Q 值長條會整段消失(基準沒有
    meta)—— 那正是實際跑起來看到的症狀。

    Args:
        args: 只用到 ``seat``(子程序啟動時的暫定座位)。
        weights: 要載的權重。每一項可以是 ``(名字, 路徑)`` 或單純的路徑;
            後者會退回用檔名當名字。即時模式由風格選單決定,所以是參數而不是
            從 ``args.mortal`` 讀 —— 那個只是啟動時的初值,使用者換了風格
            之後再回頭讀它就會載回舊的。

    Note:
        **名字是畫面上唯一分得出誰是誰的東西**,所以優先用設定檔寫的風格名
        (「愛鳴牌」)而不是檔名(``style_call_high``)。後者要使用者在腦裡
        翻譯一次才知道那是什麼,而比較欄位正是最需要一眼看懂的地方。
    """
    from mia.engine.mortal import mortal_engine

    engines: list[AIEngine] = []
    for item in weights:
        label, path = item if isinstance(item, tuple) else (Path(item).stem, item)
        engines.append(mortal_engine(path, seat=args.seat, name=label))
    engines.append(DummyEngine(name=BASELINE_NAME))
    return engines


def build_styles(args: argparse.Namespace, ui_state: UiState) -> StyleChoice:
    """組出風格選單的內容。

    來源有兩個,而 ``--mortal`` 排在前面:命令列是明確的一次性指定,設定檔是
    常備清單。命令列給了就自成一項並選它 —— 但**其他項仍然留著**,所以用
    ``--mortal`` 開起來之後照樣可以在 UI 上換去別的風格。

    上次選的那個(``ui_state.style``)優先於設定檔的 ``default``,除非命令列
    有指定。設定檔改過之後舊名字可能已經不在,:class:`StyleChoice` 會自己
    退回第一個可用的。
    """
    from mia.config.loader import load_config

    profiles: list[StyleProfile] = []
    if args.mortal:
        profiles.append(
            StyleProfile(CLI_STYLE, tuple(_abs(w) for w in args.mortal)),
        )
    config = load_config()
    profiles.extend(
        StyleProfile(p.name, tuple(_abs(w) for w in p.weights)) for p in config.engines.profiles
    )
    wanted = CLI_STYLE if args.mortal else (ui_state.style or config.engines.default)
    # 比較對象不受 `--mortal` 影響:那個旗標決定的是「主要跑哪幾份」,而上次
    # 開著的比較是另一個選擇。撞在一起或名字不存在時 StyleChoice 會當成不比較。
    return StyleChoice(tuple(profiles), wanted, ui_state.compare_style)


def _abs(weights: Path | str) -> Path:
    """設定檔裡的相對路徑是相對**專案根目錄**,不是相對執行時的工作目錄。"""
    path = Path(weights).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_events(path: Path) -> list[MjaiEvent]:
    """讀事件流。與 ``tools/advise.py`` 同一套,兩種格式都吃。"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from advise import load_events as _load

    events, _ = _load(path)
    return events


def run_replay(args: argparse.Namespace, model: ViewModel) -> None:
    """照事件順序重播,每 ``interval`` 毫秒一步。

    用 QTimer 而不是背景執行緒:引擎的 react 是同步的、單次 10~20 ms,直接在
    主執行緒跑不會讓 UI 卡住,而且完全避開「Qt widget 只能在主執行緒動」
    這個限制。真正接上遊戲時才需要執行緒,那是另一件事。
    """
    events = load_events(args.replay)
    if not events:
        raise SystemExit(f"{args.replay} 裡沒有事件")

    seat = next((int(getattr(e, "id", 0)) for e in events if e.TYPE == "start_game"), 0)
    args.seat = seat
    tracker = HandTracker(_name="ui")
    group = EngineGroup(build_engines(args))
    group.start()
    model.set_notices([tr("重播 {name} — 自己坐 {seat}", name=args.replay.name, seat=seat)])

    step = iter(range(len(events)))

    def advance() -> None:
        try:
            index = next(step)
        except StopIteration:
            model.set_notices([tr("重播結束({count} 個事件)", count=len(events))])
            group.close()
            timer.stop()
            return

        event = events[index]
        tracker.feed(event)
        model.update_packet_hand(tracker.tiles, drawn=tracker.drawn)
        result = group.react(event)
        # 只在有人真的要動作時換掉建議 —— 每一步都覆蓋會讓畫面在「切 3s」與
        # 「不需要動作」之間閃,而後者佔了九成的事件
        if result.actions:
            model.update_advices(result.advices)

    timer = QTimer()
    timer.timeout.connect(advance)
    timer.start(max(1, round(1000 / args.speed)))
    # 掛在 model 上避免被 GC —— QTimer 沒有 parent 時會被當成暫時物件回收
    model._timer = timer  # type: ignore[attr-defined]  # noqa: SLF001


class _RememberedCanvas:
    """把畫布尺寸的選擇轉給 runtime,順手記到磁碟。

    這一層存在的理由只有「記住」::class:`LiveRuntime` 不該知道
    ``data/ui_state.json`` 這種東西存不存在,而 :class:`PanelWindow` 也不該。
    持久化的決定屬於接線的這一層。
    """

    def __init__(self, runtime: LiveRuntime, state: UiState) -> None:
        self._runtime = runtime
        self._state = state

    def can_pick_canvas(self) -> bool:
        return self._runtime.can_pick_canvas()

    def canvas(self) -> str | None:
        return self._runtime.canvas()

    def set_canvas(self, key: str | None) -> None:
        self._runtime.set_canvas(key)
        self._state.canvas = key
        # 使用者自己動過了 —— 從此不再由程式挑,即使他選的是「自動偵測」
        self._state.canvas_chosen = True
        self._state.save()


class _RememberedHandRoi:
    """把框選的結果轉給擷取執行緒,順手記到磁碟,並負責「去哪抓一張畫面」。

    與 :class:`_RememberedCanvas` 同一個模式,多一件事:**抓畫面**。
    那是接線層的事 —— 側邊視窗只知道「要一張 Frame」,不知道後端怎麼建、
    該找哪個視窗;而找哪個視窗取決於現在選的版本,那個格子在這裡。

    不經過 :class:`LiveRuntime`:框選不需要重啟任何東西。
    :class:`~mia.calibration.manual.HandRoiChoice` 每一幀都被讀一次,
    所以框完下一幀就生效。
    """

    def __init__(
        self,
        choice: HandRoiChoice,
        state: UiState,
        platform: PlatformChoice,
        config: AppConfig,
    ) -> None:
        self._choice = choice
        self._state = state
        self._platform = platform
        self._config = config

    def can_pick_hand_roi(self) -> bool:
        return True

    def grab_frame(self) -> Frame:
        from mia.live.snapshot import grab_game_frame

        return grab_game_frame(self._config, self._platform.value)

    def hand_roi(self) -> NormRect | None:
        return self._choice.value

    def set_hand_roi(self, rect: NormRect | None) -> None:
        if rect is None:
            self._choice.clear()
        else:
            self._choice.set(rect)
        self._state.hand_roi = self._choice.as_tuple()
        self._state.save()


class _RememberedTableRect:
    """把框選的牌桌矩形轉給擷取執行緒,順手記到磁碟。

    與 :class:`_RememberedHandRoi` 同一個模式,包括「去哪抓一張畫面」——
    兩個對話框要的都是一張現在的遊戲畫面,而那怎麼抓是接線層的事。

    一樣不經過 :class:`LiveRuntime`:框選不需要重啟任何東西。
    :class:`~mia.calibration.manual.TableRectChoice` 被
    :class:`~mia.calibration.stable.StableCalibrator` 每一幀讀一次,
    值變了它會自己作廢舊的鎖定重算 —— 所以框完下一幀就生效。
    """

    def __init__(
        self,
        choice: TableRectChoice,
        state: UiState,
        platform: PlatformChoice,
        config: AppConfig,
    ) -> None:
        self._choice = choice
        self._state = state
        self._platform = platform
        self._config = config

    def can_pick_table_rect(self) -> bool:
        return True

    def grab_frame(self) -> Frame:
        from mia.live.snapshot import grab_game_frame

        return grab_game_frame(self._config, self._platform.value)

    def table_rect(self) -> NormRect | None:
        return self._choice.value

    def set_table_rect(self, rect: NormRect | None) -> None:
        if rect is None:
            self._choice.clear()
        else:
            self._choice.set(rect)
        self._state.table_rect = self._choice.as_tuple()
        self._state.save()


class _RememberedDangerSource:
    """把「強制使用圖像辨識」轉給 runtime,順手記到磁碟。

    與 :class:`_RememberedPlatform` 同一個模式。值得記住的理由也類似:
    會去勾它的人是在**比較兩條路**,而那不是一次性的動作 —— 每次啟動都要
    重勾的話,比較到一半重開程式就白做了。
    """

    def __init__(self, runtime: LiveRuntime, state: UiState) -> None:
        self._runtime = runtime
        self._state = state

    def can_pick_danger_source(self) -> bool:
        return self._runtime.can_pick_danger_source()

    def danger_vision_only(self) -> bool:
        return self._runtime.danger_vision_only()

    def set_danger_vision_only(self, on: bool) -> None:
        self._runtime.set_danger_vision_only(on)
        self._state.danger_vision_only = self._runtime.danger_vision_only()
        self._state.save()

    def danger_source_name(self) -> str | None:
        return self._runtime.danger_source_name()


class _Preferences:
    """設定頁的「語言與更新」:語言存進介面設定,版本、檢查更新、重新啟動。

    重新啟動不是當場開新的:先讓這一個照正常流程收掉(引擎、擷取子程序、瀏覽器),
    再由 :func:`main` 的收尾開新的。兩個 MIA 同時在的話會搶同一個瀏覽器設定檔。
    """

    def __init__(self, state: UiState, runtime: LiveRuntime | None, app: QApplication) -> None:
        self._state = state
        self._runtime = runtime
        self._app = app
        #: 打開更新視窗。``install_menu`` 建好選單之後才有。
        self.updates: Callable[[], None] | None = None
        self.restart_requested = False
        self.clear_requested = False

    def language(self) -> str:
        return i18n.language()

    def set_language(self, code: str) -> None:
        self._state.language = code
        self._state.save()

    def version(self) -> str:
        from mia.distribution.service import configuration

        return str(configuration()["version"])

    def check_updates(self) -> None:
        if self.updates is not None:
            self.updates()

    def busy(self) -> bool:
        runtime = self._runtime
        return runtime is not None and (
            runtime.game_running() or any(f.enabled for f in runtime.feature_list)
        )

    def restart(self) -> None:
        self.restart_requested = True
        self._app.quit()

    def data_folders(self) -> tuple[str, ...]:
        from mia.distribution.layout import LAYOUT

        return tuple(str(path) for path in LAYOUT.owned_data())

    def clear_data(self) -> None:
        self.clear_requested = True
        self._app.quit()


def _clear_data(folders: Sequence[Path]) -> None:
    """刪掉 MIA 自己的資料夾。在 :func:`main` 的收尾、所有子程序都收掉之後才跑。

    log 檔還開著的話 Windows 刪不掉,所以先關 log;瀏覽器剛結束時檔案可能還鎖著
    一下子,多試幾次。只刪 :meth:`Layout.owned_data` 給的那幾個,而且名字要對得上。
    """
    import shutil
    import time

    from loguru import logger as log

    log.remove()
    for folder in folders:
        if folder.name not in ("MIA", "userdata") or folder == folder.parent:
            continue
        for _ in range(10):
            shutil.rmtree(folder, ignore_errors=True)
            if not folder.exists():
                break
            time.sleep(0.5)


def _relaunch() -> None:
    """用同樣的參數再開一次 MIA。更新後的啟動檢查參數不帶:那只屬於更新完的第一次啟動。"""
    from PySide6.QtCore import QProcess

    args = list(sys.argv[1:])
    if "--update-health" in args:
        index = args.index("--update-health")
        del args[index : index + 3]
    if getattr(sys, "frozen", False):
        QProcess.startDetached(sys.executable, args)
    else:
        QProcess.startDetached(sys.executable, [sys.argv[0], *args])


class _RememberedPlatform:
    """把版本的選擇轉給 runtime,順手記到磁碟。

    與 :class:`_RememberedCanvas` 同一個模式,理由也一樣:「記住」是接線層的
    事,:class:`LiveRuntime` 不該知道 ``data/ui_state.json`` 存不存在。

    這一項特別值得記住:換版本不是臨時的調整,是「我現在都玩 Steam 版」。
    每次啟動都要重選一次的話,那個選單等於沒做。
    """

    def __init__(self, runtime: LiveRuntime, state: UiState) -> None:
        self._runtime = runtime
        self._state = state

    def can_pick_platform(self) -> bool:
        return self._runtime.can_pick_platform()

    def platform(self) -> str:
        return self._runtime.platform()

    def set_platform(self, value: str) -> None:
        self._runtime.set_platform(value)
        self._state.platform = self._runtime.platform()
        self._state.save()


class _RememberedStyle:
    """把風格的選擇轉給 runtime,順手記到磁碟。

    與 :class:`_RememberedCanvas` 同一個模式,理由也一樣:「記住」是接線層的
    事,:class:`LiveRuntime` 不該知道 ``data/ui_state.json`` 存不存在。

    用 ``--mortal`` 開起來時**不記**:那一項是命令列臨時指定的,名字
    「命令列指定」在下次沒帶旗標的啟動裡會對不上任何東西。使用者在 UI 上
    改成別的風格才寫回去 —— 那是他真的選的。
    """

    def __init__(self, runtime: LiveRuntime, state: UiState) -> None:
        self._runtime = runtime
        self._state = state

    def can_pick_style(self) -> bool:
        return self._runtime.can_pick_style()

    def styles(self) -> tuple[str, ...]:
        return self._runtime.styles()

    def style(self) -> str | None:
        return self._runtime.style()

    def set_style(self, name: str) -> None:
        self._runtime.set_style(name)
        if name != CLI_STYLE:
            self._state.style = name
        # 換主要風格可能把比較對象撞掉(不能跟自己比),所以兩個欄位一起寫回去
        # —— 只存主要那個的話,下次啟動會把一個已經被撞掉的比較對象讀回來。
        self._state.compare_style = self._runtime.compare()
        self._state.save()

    def compare(self) -> str | None:
        return self._runtime.compare()

    def set_compare(self, name: str | None) -> None:
        self._runtime.set_compare(name)
        self._state.compare_style = self._runtime.compare()
        self._state.save()


class _RememberedRecognition:
    def __init__(self, runtime: LiveRuntime, state: UiState) -> None:
        self._runtime, self._state = runtime, state

    def can_pick_recognition(self) -> bool:
        return self._runtime.can_pick_recognition()

    def recognition_backend(self) -> str:
        return self._runtime.recognition_backend()

    def set_recognition_backend(self, value: str) -> None:
        self._runtime.set_recognition_backend(value)
        self._state.recognition_backend = self._runtime.recognition_backend()
        self._state.save()


class _RememberedYoloDevice:
    """YOLO 跑 CPU 還是 GPU,轉給 runtime 並記到磁碟。"""

    def __init__(self, runtime: LiveRuntime, state: UiState) -> None:
        self._runtime, self._state = runtime, state

    def can_pick_yolo_device(self) -> bool:
        return self._runtime.can_pick_yolo_device()

    def yolo_device(self) -> str:
        return self._runtime.yolo_device()

    def yolo_running(self) -> bool:
        return self._runtime.yolo_running()

    def set_yolo_device(self, value: str) -> None:
        self._runtime.set_yolo_device(value)
        self._state.yolo_device = self._runtime.yolo_device()
        self._state.save()


class _RememberedNotices:
    """「不再顯示」的提醒記到磁碟。與其他 ``_Remembered*`` 同一個理由:持久化屬於接線層。"""

    def __init__(self, state: UiState) -> None:
        self._state = state

    def wants(self, key: str) -> bool:
        return key not in self._state.dismissed_notices

    def dismiss(self, key: str) -> None:
        if key not in self._state.dismissed_notices:
            self._state.dismissed_notices = (*self._state.dismissed_notices, key)
            self._state.save()


class _RememberedAdviceSource:
    """把「AI 建議走圖像辨識」轉給 runtime,順手記到磁碟。"""

    def __init__(self, runtime: LiveRuntime, state: UiState) -> None:
        self._runtime = runtime
        self._state = state

    def can_pick_advice_source(self) -> bool:
        return self._runtime.can_pick_advice_source()

    def advice_vision_only(self) -> bool:
        return self._runtime.advice_vision_only()

    def advice_uses_screen(self) -> bool:
        return self._runtime.advice_uses_screen()

    def set_advice_vision_only(self, on: bool) -> None:
        self._runtime.set_advice_vision_only(on)
        self._state.advice_vision_only = self._runtime.advice_vision_only()
        self._state.save()


def build_live_runtime(
    args: argparse.Namespace,
    model: ViewModel,
    *,
    canvas: CanvasChoice | None = None,
    style: StyleChoice | None = None,
    platform: PlatformChoice | None = None,
    hand_roi: HandRoiChoice | None = None,
    table_rect: TableRectChoice | None = None,
    danger_source: DangerSourceChoice | None = None,
    advice_source: AdviceSourceChoice | None = None,
    event_log: EventLog | None = None,
    recognition: RecognitionChoice | None = None,
    yolo_device: YoloDeviceChoice | None = None,
) -> LiveRuntime:
    """組出 runtime。**什麼都還沒開始** —— 瀏覽器等使用者按「開始遊戲」,
    三個功能等使用者撥開關。

    工廠是延遲呼叫的:``PacketWorker`` 一建立就會去組引擎,而 Mortal 要載
    130MB 權重。使用者沒打開 AI 建議的話,那 10 秒完全不該花。

    兩條路各自獨立:沒有 ``--mortal`` 也可以只用畫面辨識,擷取子程序起不來
    也不影響 CV。這正是三個功能刻意解耦的地方。
    """
    from mia import features
    from mia.config.loader import load_config
    from mia.live import PacketWorker, UpdateBus, VisionWorker, capture_command
    from mia.live.advice import VisionAdviceWorker
    from mia.live.danger import DangerWorker
    from mia.live.runtime import Feature, Worker
    from mia.live.source import CaptureLauncher
    from mia.live.table import TableLink, TableWorker
    from mia.live.yolo import YoloDangerWorker, YoloHub, YoloStreamSource, YoloVisionWorker
    from mia.vision.tiles.classify import DEFAULT_SKIN

    danger_source = danger_source if danger_source is not None else DangerSourceChoice()
    advice_source = advice_source if advice_source is not None else AdviceSourceChoice()
    recognition = recognition if recognition is not None else RecognitionChoice()
    yolo_device = yolo_device if yolo_device is not None else YoloDeviceChoice()
    yolo_hub = YoloHub()
    bus = UpdateBus()
    feature_list: list[Feature] = []
    capture: CaptureLauncher | None = None
    #: 放銃分析那條路要的東西。兩邊都可能不存在(--no-packets / --no-vision),
    #: 而它只要**其中一個**就跑得起來 —— 這正是它有兩種實作的意義。
    packets_for_danger: Callable[[], Path] | None = None
    screen_for_danger: TableLink | None = None

    if not args.no_packets:
        if args.tail:
            # 別人已經在錄了,只跟著走 —— 不要再開一個擷取子程序去搶同一個瀏覽器
            tail: Path = args.tail

            def dump_path() -> Path:
                return tail
        else:
            capture = CaptureLauncher(
                lambda dump: capture_command(
                    dump,
                    mode=args.capture_mode,
                    url=args.url,
                    user_data_dir=None if args.fresh_profile else args.user_data_dir,
                    connect=args.connect,
                    # 每次開瀏覽器才讀:使用者可能在上一場結束後才改選單
                    canvas=canvas.key if canvas else None,
                    # 開下去之後還想改尺寸就只能靠這個檔案
                    control=dump.parent / "control.json",
                ),
                root=DATA_DIR / "live",
            )
            # 路徑是 launcher 懶決定的:每按一次「開始遊戲」換一個新檔案,所以
            # 這裡不能先取出來存著 —— 那樣第二場會繼續讀第一場的檔案。
            launcher = capture

            def dump_path() -> Path:
                return launcher.dump

        def make_packets() -> Worker:
            # from_start=True:座位、寶牌、誰立直了全在先前的事件裡,所以
            # 中途才打開開關也要從頭讀一遍把局面追上來
            #
            # 權重在**這裡**才從 style 讀,不是在外面先取出來存著 —— 使用者
            # 換風格靠的正是「關掉再開」,先取出來的話第二次開起來還是舊的。
            no_packets = platform is not None and platform.value != WEB
            if screen_for_danger is not None and (no_packets or advice_source.vision_only):
                # Steam 版沒有封包,事件流只能從畫面組;網頁版是玩家自己選的。
                return VisionAdviceWorker(
                    bus,
                    config=load_config().roi,
                    engines=build_engines(args, style.named_weights if style else ()),
                    link=screen_for_danger,
                    skin=args.skin or DEFAULT_SKIN,
                    source_factory=(
                        lambda callback: YoloStreamSource(
                            yolo_hub, callback, name=RecognitionChoice.NAMES[recognition.value]
                        )
                    ) if recognition.value in ("yolo", "hybrid") else None,
                )
            return PacketWorker(
                bus,
                dump=dump_path(),
                engines=build_engines(args, style.named_weights if style else ()),
                from_start=True,
            )

        feature_list.append(Feature(features.ADVICE, make_packets))
        packets_for_danger = dump_path


    if not args.no_vision:
        config = load_config()
        skin = args.skin or DEFAULT_SKIN

        # 擷取那條路與牌桌那條路之間的轉接點。**在這裡造一次** ——
        # 兩個功能各自開關,而每次開啟都會造一個新的 worker,
        # 所以中間要一個不會被重建的東西。見 mia.live.table.TableLink。
        link = TableLink()

        def make_vision() -> Worker:
            # platform 在**這裡**才從格子讀,不是在外面先取出來 —— 換版本靠的
            # 正是「關掉再開」(LiveRuntime.set_platform 會重啟畫面辨識),
            # 先取出來的話第二次開起來還是對著上一版的視窗找。
            yolo_hub.clear()
            if recognition.value in ("yolo", "hybrid"):
                return YoloVisionWorker(bus, config=config, hub=yolo_hub, canvas=canvas,
                    platform=platform.value if platform else WEB, hand_roi=hand_roi,
                    table_rect=table_rect, hybrid=recognition.value == "hybrid", skin=skin,
                    device=yolo_device.value)
            return VisionWorker(
                bus,
                config=config,
                skin=skin,
                canvas=canvas,
                platform=platform.value if platform else WEB,
                hand_roi=hand_roi,
                table_rect=table_rect,
                sink=link,
            )

        feature_list.append(Feature(features.VISION, make_vision))
        screen_for_danger = link

    if packets_for_danger is not None or screen_for_danger is not None:

        def make_danger() -> Worker:
            """放銃分析。**走哪條路在這裡決定,不是使用者選的。**

            有封包就用封包(準),沒有就用畫面。使用者要的是「告訴我哪張牌
            危險」,不是「選一個資料來源」—— 見 features.DangerSourceChoice。

            設定頁上的「強制用純畫面」是例外,給開發與比較用:同一個局面
            兩條路的答案擺在一起,差別一眼就看得到。

            封包那條 from_start=True,理由很硬:安全牌是**整局累積**出來的,
            從中途接上會少掉前面所有的捨牌,而少掉的方向是把安全牌說成
            不安全(保守),不是反過來。
            """
            use_screen = screen_for_danger is not None and (
                packets_for_danger is None or danger_source.vision_only
            )
            if use_screen:
                assert screen_for_danger is not None
                if recognition.value in ("yolo", "hybrid"):
                    return YoloDangerWorker(bus, yolo_hub,
                                            name=RecognitionChoice.NAMES[recognition.value])
                worker = TableWorker(bus, config=load_config().roi, skin=args.skin or DEFAULT_SKIN)
                screen_for_danger.attach(worker)
                return worker
            assert packets_for_danger is not None
            return DangerWorker(bus, dump=packets_for_danger(), from_start=True)

        feature_list.append(Feature(features.DANGER, make_danger))


    if not feature_list:
        raise SystemExit("--no-vision 與 --no-packets 同時給了,那就沒有東西可以顯示")

    return LiveRuntime(
        model,
        bus,
        features=feature_list,
        capture=capture,
        canvas=canvas,
        style=style,
        platform=platform,
        danger_source=danger_source,
        advice_source=advice_source,
        event_log=event_log,
        recognition=recognition,
        yolo_device=yolo_device,
    )


def start_live(runtime: LiveRuntime, model: ViewModel) -> None:
    """讓 pump 開始跑。瀏覽器與三個功能都還沒啟動。"""
    runtime.start()
    timer = QTimer()
    timer.timeout.connect(runtime.pump)
    timer.start(PUMP_INTERVAL_MS)
    # 掛在 model 上避免被 GC —— QTimer 沒有 parent 時會被當成暫時物件回收
    model._timer = timer  # type: ignore[attr-defined]  # noqa: SLF001


def run_session(args: argparse.Namespace, model: ViewModel) -> None:
    """把錄下的畫面跑一次 CV。驗的是功能 1。"""
    from mia.calibration.table import Calibration
    from mia.config.loader import load_config
    from mia.recorder import SessionReader
    from mia.utils.geometry import Size
    from mia.vision.roi import RoiSet
    from mia.vision.tiles.classify import TemplateSet, classify_hand
    from mia.vision.tiles.hand import read_hand

    session = SessionReader(args.session)
    if session.table_rect is None:
        raise SystemExit("session 沒有 table_rect —— 錄製時校正沒鎖定")

    records = [r for r in session.manifest.frames if r.changed]
    if not records:
        raise SystemExit("session 裡沒有有變化的幀")

    first = session.load_image(records[0])
    height, width = first.shape[:2]
    config = load_config()
    rois = RoiSet(
        config.roi,
        Calibration(session.table_rect, Size(width, height), source="manual"),
    )
    box = rois["own_hand"].rect
    templates = TemplateSet.load()
    model.set_notices(
        [tr("重播畫面 {name} — {count} 幀", name=args.session.name, count=len(records))]
    )

    step = iter(range(len(records)))

    def advance() -> None:
        try:
            index = next(step)
        except StopIteration:
            model.set_notices([tr("重播結束({count} 幀)", count=len(records))])
            timer.stop()
            return

        roi = session.load_image(records[index])[box.as_slice()]
        hand = read_hand(roi)
        concealed, drawn = classify_hand(roi, hand, templates)
        model.update_cv_hand(
            [m.label for m in concealed],
            drawn=drawn.label if drawn else None,
            confident=all(m.is_confident for m in (*concealed, *(x for x in [drawn] if x))),
        )

    timer = QTimer()
    timer.timeout.connect(advance)
    timer.start(max(1, round(1000 / args.speed)))
    model._timer = timer  # type: ignore[attr-defined]  # noqa: SLF001


def run_demo(model: ViewModel) -> None:
    """一組寫死的資料。只為了看版面,不代表任何真實局面。"""
    from mia.engine.base import Advice
    from mia.mjai import Dahai

    model.update_packet_hand((*DEMO_HAND, "F"), drawn="F")
    # mask_bits 的位元位置要真的對應那幾張牌,q_values 也要照索引升冪 ——
    # 隨便填的話畫面上會出現「建議切 E」但候選清單裡根本沒有 E,那種示範
    # 比沒有示範更糟。9m=8、8p=16、3s=20、E=27,最高分落在 E。
    model.update_advices(
        [
            Advice(
                "mortal_298k",
                Dahai(actor=0, pai="E", tsumogiri=False),
                {
                    "mask_bits": (1 << 8) | (1 << 16) | (1 << 20) | (1 << 27),
                    "q_values": [0.94, 0.31, -0.55, 1.28],
                },
                14.0,
            ),
            Advice("baseline", Dahai(actor=0, pai="9m", tsumogiri=False), None, 0.4),
        ]
    )
    model.set_notices([tr("示範資料 —— 不是真實局面")])


def _quit_on_signals(app: QApplication) -> None:
    """讓 Ctrl-C 與 SIGTERM 走正常的關閉流程。

    預設行為下 SIGTERM 直接終止行程,``finally`` 不會跑 —— 引擎子程序會因為
    stdin 收到 EOF 自己結束,但**擷取子程序不會**:那是一個獨立的 Chromium,
    父程序死掉它照樣開著。留一個孤兒瀏覽器在螢幕上是使用者看得到的問題。

    Python 只在位元組碼之間處理訊號,而 ``app.exec()`` 卡在 C 裡面。即時模式
    本來就有一個 100 ms 的 QTimer 在跑,解譯器每一次 tick 都會拿回控制權,
    所以處理函式最慢在 100 ms 內生效。
    """
    import signal

    def quit_app(signum: int, _frame: object) -> None:
        print(f"\n收到訊號 {signum},正在關閉…")
        app.quit()

    signal.signal(signal.SIGINT, quit_app)
    signal.signal(signal.SIGTERM, quit_app)


def _default_canvas(app: QApplication, state: UiState) -> str | None:
    """第一次啟動時**由程式決定**一個固定畫布尺寸。

    自動偵測(剝除啟發式)一直是預設值,而它會在某些視窗尺寸下安靜地鎖進一個
    偏掉的矩形(見 :mod:`mia.calibration.canvas`)。穩的那條路不該要使用者自己
    去選單裡找 —— 預設就該是固定尺寸,自動偵測才是例外。

    挑螢幕放得下的最大的一個:畫布越大牌面像素越多,模板比對越穩。

    使用者動過選單之後(``canvas_chosen``)就完全不管了,即使他選的是自動偵測
    —— 那是他明確要的。
    """
    if state.canvas_chosen:
        return state.canvas
    screen = app.primaryScreen()
    if screen is None:  # 無頭環境
        return state.canvas
    available = screen.availableGeometry()
    canvas = best_fit(available.width(), available.height())
    if canvas is None:
        logger.info(
            "桌面 {}x{} 放不下任何預設畫布,改用自動偵測", available.width(), available.height()
        )
        return state.canvas
    logger.info(
        "畫布尺寸自動選定 {}(桌面 {}x{})", canvas.label, available.width(), available.height()
    )
    state.canvas = canvas.key
    state.save()
    return canvas.key


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--live", action="store_true", help="真的接上遊戲(畫面 + 封包)")
    source.add_argument("--replay", type=Path, help="重播封包錄影(引擎真的在跑)")
    source.add_argument("--session", type=Path, help="重播畫面錄影(跑 CV)")
    source.add_argument("--demo", action="store_true", help="塞假資料看版面")
    parser.add_argument("--mortal", action="append", metavar="WEIGHTS", help="加一個 Mortal 引擎")
    parser.add_argument("--speed", type=float, default=4.0, help="重播速度(步/秒),預設 4")
    parser.add_argument("--skin", default=None, help="牌面素材皮膚")
    parser.add_argument("--log-level", default="WARNING")

    live = parser.add_argument_group("即時模式(--live)")
    live.add_argument("--no-vision", action="store_true", help="不跑畫面辨識,只要 AI 建議")
    live.add_argument("--no-packets", action="store_true", help="不接封包,只要畫面辨識")
    live.add_argument(
        "--tail",
        type=Path,
        metavar="WS.JSONL",
        help="跟著別的程序正在寫的錄影檔走,不自己開擷取子程序",
    )
    from mia.distribution.layout import LAYOUT

    live.add_argument(
        "--capture-mode",
        default="cdp",
        # 發布版不提供 MITM(要使用者自己裝並信任 CA 憑證),見 mia.distribution.capture。
        choices=("cdp",) if LAYOUT.packaged else ("cdp", "proxy", "local"),
        help="封包擷取方式,預設 cdp(零前置設定)",
    )
    live.add_argument("--url", help="要開啟的網址,預設網頁版雀魂")
    live.add_argument(
        "--user-data-dir",
        default=str(DEFAULT_PROFILE),
        help="瀏覽器設定檔目錄,登入狀態留在這裡(預設 data/live/chrome-profile)",
    )
    live.add_argument(
        "--fresh-profile",
        action="store_true",
        help="每次都用全新的瀏覽器設定檔(不保留登入)。測第一次登入流程時才需要",
    )
    live.add_argument("--connect", metavar="ENDPOINT", help="連到已在跑的瀏覽器")
    args = parser.parse_args(argv)
    args.seat = 0

    setup_logging(level=args.log_level)
    # 要在 QApplication **之前** —— Qt 初始化 Cocoa 時就把名字讀走了,
    # 之後再改,Dock 上已經是「Python」了。見 mia.ui.identity。
    apply_identity()
    app = QApplication(sys.argv[:1])
    apply_identity(app)
    # 設在 app 上,所有視窗預設就有 —— 少了它,Dock 與工作列上是一個空白方塊。
    app.setWindowIcon(app_icon())

    model = ViewModel()

    # Overlay 與側邊視窗訂閱**同一個** ViewModel —— 兩種呈現方式,一份狀態。
    # 它自己記得上次是開著還是收著,所以這裡不需要命令列參數。
    #
    # 狀態要在 runtime **之前**讀:上次選的畫布尺寸得跟著進去,不然第一次按
    # 「開始遊戲」會用自動偵測開,使用者要再改一次選單才生效。
    ui_state = UiState.load()
    canvas = CanvasChoice(Canvas.parse(_default_canvas(app, ui_state)))
    # 同理:上次選的風格也要在建 runtime 之前就備好,否則第一次打開
    # 「AI 建議」會載預設那份,使用者得再動一次選單。
    style = build_styles(args, ui_state)
    # 同理:上次選的版本也要先備好。少了這一步,記住 Steam 版的人每次啟動
    # 都會先看到一個以網頁版為前提的畫面(「開始遊戲」可按、三個開關都亮著),
    # 要自己再去設定頁改一次。
    platform = PlatformChoice(ui_state.platform)
    # 同理:上次框的手牌範圍也要先備好。沒備的話第一次打開畫面辨識會先跑
    # 一次牌桌校正(Steam 版上那條路本來就走不通),使用者得再框一次。
    hand_roi = HandRoiChoice(ui_state.hand_roi)
    # 同理:上次框的牌桌矩形也要先備好。沒備的話第一次開畫面辨識會先去剝
    # 一次邊框,而使用者當初會去框正是因為那條路在他的環境下走不通。
    table_rect = TableRectChoice(ui_state.table_rect)
    danger_source = DangerSourceChoice(ui_state.danger_vision_only)
    advice_source = AdviceSourceChoice(ui_state.advice_vision_only)
    recognition = RecognitionChoice(ui_state.recognition_backend)
    yolo_device = YoloDeviceChoice(ui_state.yolo_device)
    event_log = EventLog()
    # 視窗比對條件要與擷取執行緒讀的是同一份 —— 兩邊找的必須是同一個視窗,
    # 否則使用者框的是 A、辨識跑的是 B。
    from mia.config.loader import load_config

    app_config = load_config()

    # runtime 必須在視窗**之前**建好:視窗上的開關要接到它。反過來的話開關
    # 只能先畫成停用,之後再想辦法補接 —— 而那正是最容易忘記做的一步。
    runtime: LiveRuntime | None = (
        build_live_runtime(
            args,
            model,
            canvas=canvas,
            style=style,
            platform=platform,
            hand_roi=hand_roi,
            table_rect=table_rect,
            danger_source=danger_source,
            advice_source=advice_source,
            event_log=event_log,
            recognition=recognition,
            yolo_device=yolo_device,
        )
        if args.live
        else None
    )

    # options 是**兩個視窗共用**的,所以只放兩邊都收的參數。側邊視窗獨有的
    # 東西一律寫在下面的呼叫裡 —— 塞進 options 的話 Overlay 會收到一個它不
    # 認得的關鍵字,而 `**options` 加上 type: ignore 讓 mypy 看不出來,
    # 要到真的執行才炸(canvas 就這樣炸過一次)。
    options: dict[str, object] = {}
    if args.skin:
        options["skin"] = args.skin
    if runtime is not None:
        options["switchboard"] = runtime
    overlay = OverlayWindow(
        model,
        ui_state=ui_state,
        # 混合辨識兩邊讀成不同牌時讓玩家點;只有 Overlay 有,側邊視窗不收。
        on_pick=runtime.pick_tile if runtime is not None else None,
        **options,  # type: ignore[arg-type]
    )
    model.subscribe(overlay.apply)
    log_window = EventLogWindow(event_log, ui_state=ui_state)

    # launcher 與 canvas 只給側邊視窗 —— 「開始遊戲」是一個動作而不是要顯示的
    # 狀態,畫布尺寸則是設定;Overlay 上兩者都沒有位置(鎖定之後也按不到)。
    preferences = _Preferences(ui_state, runtime, app)
    window = PanelWindow(
        model,
        event_log=log_window,
        preferences=preferences,
        overlay=overlay,
        launcher=runtime,
        canvas=_RememberedCanvas(runtime, ui_state) if runtime is not None else None,
        style=_RememberedStyle(runtime, ui_state) if runtime is not None else None,
        platform=_RememberedPlatform(runtime, ui_state) if runtime is not None else None,
        hand_roi=(
            _RememberedHandRoi(hand_roi, ui_state, platform, app_config)
            if runtime is not None and not args.no_vision
            else None
        ),
        table_rect=(
            _RememberedTableRect(table_rect, ui_state, platform, app_config)
            if runtime is not None and not args.no_vision
            else None
        ),
        danger_source=(
            _RememberedDangerSource(runtime, ui_state) if runtime is not None else None
        ),
        advice_source=(
            _RememberedAdviceSource(runtime, ui_state) if runtime is not None else None
        ),
        recognition=_RememberedRecognition(runtime, ui_state) if runtime is not None else None,
        notices=_RememberedNotices(ui_state),
        yolo_device=_RememberedYoloDevice(runtime, ui_state) if runtime is not None else None,
        gpu_setup=LocalGpuSetup(),
        **options,  # type: ignore[arg-type]
    )
    model.subscribe(window.apply)

    from mia.distribution.ui import install_menu

    preferences.updates = install_menu(window, app, runtime, gpu=window.open_gpu_setup)

    if runtime is not None:
        from mia.ui.permissions import install_permission_prompt

        install_permission_prompt(window, runtime)

    if runtime is not None:
        hold_off_app_nap()
        start_live(runtime, model)
        _quit_on_signals(app)
        print("按視窗左下角的「開始遊戲」開啟瀏覽器;三個功能的開關預設關著。")
    elif args.replay:
        run_replay(args, model)
    elif args.session:
        run_session(args, model)
    else:
        run_demo(model)

    present(window)
    # Overlay 在側邊視窗**之後**才顯示,不然置頂的側邊視窗剛 raise 上來會蓋在
    # 它前面 —— 使用者勾了卻看不到,只會以為壞了。
    if overlay.shown:
        overlay.set_shown(True)
    if log_window.shown:
        log_window.set_shown(True)
    try:
        return app.exec()
    finally:
        # 一定要收:引擎子程序與擷取子程序都不是 daemon 的孩子,漏掉會留下
        # 一個載著 130MB 權重的 Python 與一個孤兒 Chromium。
        if runtime is not None:
            runtime.stop()
        if preferences.clear_requested:
            from mia.distribution.layout import LAYOUT

            _clear_data(LAYOUT.owned_data())
        elif preferences.restart_requested:
            _relaunch()


if __name__ == "__main__":
    sys.exit(main())
