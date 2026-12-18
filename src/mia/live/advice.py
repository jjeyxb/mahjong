"""畫面 → 事件流 → 引擎建議。**完全不靠封包。**

與 :class:`~mia.live.packets.PacketWorker` 是同一件事的兩條路:那邊讀封包,這邊
只看畫面,最後都是一串 MJAI 事件餵進同一組引擎。Steam 版沒有封包,這是它唯一的路。

事件流會改寫
------------
封包的事件發生了就是發生了,這條路不是:副露的牌面晚幾秒才認好、立直要點數變了才知道。
:mod:`mia.tracker.stream` 每一輪都重算一整局,而引擎是有狀態的,不能改過去。所以:

* 新的流接得上舊的 → 只送尾巴。
* 接不上 → ``start_game`` 重來,從 ``start_kyoku`` 重播這一局。

Mortal 重播一局只要幾十毫秒到一秒,而且只在有新知識時才發生。這比「等到確定才送」好:
那要等四五秒,輪到自己的時候還沒排到。

引擎崩潰不必等下一局
--------------------
送進去的事件是推測的,錯了引擎會報錯。但錯的事件之後多半會被改寫,所以流改掉了就把引擎救回來、
重播這一局。沒改到出錯的那一段就不救,救了也只是再崩潰一次。
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import Protocol

from mia.config.models import RoiConfig
from mia.engine.base import Advice, AIEngine, EngineError
from mia.engine.multiplex import EngineGroup, GroupResult
from mia.live.bus import Advices, EventStream, UpdateBus, WorkerStatus
from mia.live.table import TableLink, TableWorker
from mia.mjai.events import Dora, EndKyoku, MjaiEvent, ReachAccepted, StartGame
from mia.tracker import Stream
from mia.utils.logging import logger
from mia.vision.tiles.classify import DEFAULT_SKIN

__all__ = ["StreamFeeder", "VisionAdviceWorker"]

#: 沒有新的事件流時最多等多久再看一次要不要停。有新的會馬上被叫醒。
_IDLE = 0.5

#: 畫面這條路的自己永遠是 0:座位是依視角算的,見 :class:`~mia.live.table.TableWorker`。
_OWN_SEAT = 0

#: 不換人、也不會有自己的決策的事件。見 :meth:`StreamFeeder.update`。
_BOOKKEEPING = (ReachAccepted, Dora)


class StreamSource(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...


class StreamFeeder:
    """把每一輪的事件流接到引擎。

    Attributes:
        rewinds: 重播過幾次。一直增加代表事件流不穩定。
    """

    def __init__(self, group: EngineGroup) -> None:
        self._group = group
        self._kyoku: int | None = None
        self._sent: tuple[MjaiEvent, ...] = ()
        self._started = False
        # 上次讓引擎崩潰的事件流,到出錯的那個事件為止。
        self._crashed: tuple[MjaiEvent, ...] | None = None
        self.rewinds = 0

    def update(self, kyoku: int, events: Sequence[MjaiEvent]) -> GroupResult | None:
        """送一輪。回傳最後一個新事件的結果,沒有新事件回 ``None``。

        Args:
            kyoku: 第幾局。換了就先收掉上一局。
            events: 這一局完整的事件流,從 ``start_kyoku`` 起。
        """
        stream = tuple(events)
        if kyoku != self._kyoku:
            if self._sent:
                self._group.react(EndKyoku())
            self._kyoku = kyoku
            self._sent = ()
            self._crashed = None
            if self._group.revive():
                self._started = False
        if not stream or stream == self._sent:
            return None
        crashed = self._crashed
        if crashed is not None and stream[: len(crashed)] != crashed:
            self._crashed = None
            if self._group.revive():
                self._started = False
        sent = len(self._sent)
        if not self._started or stream[:sent] != self._sent:
            self.rewinds += self._started
            self._group.react(StartGame(id=_OWN_SEAT))
            self._started = True
            self._sent = ()
        result = None
        for index, event in enumerate(stream[len(self._sent) :], len(self._sent)):
            reacted = self._group.react(event)
            if reacted.failures:
                result = reacted
                self._crashed = stream[: index + 1]
                break
            # 立直成立、翻寶牌不換人,也不會有自己的決策,不能蓋掉前一個事件的:樣板把上家的
            # 「立直、宣言牌、立直成立」一次排出來,宣言牌能不能吃碰的答案原本被立直成立蓋掉,
            # 建議停在上一手、不告訴你吃還是跳過;自己暗槓之後「嶺上摸牌、翻寶牌」也一樣。
            if result is None or reacted.decisions or not isinstance(event, _BOOKKEEPING):
                result = reacted
        self._sent = stream
        return result


class VisionAdviceWorker(threading.Thread):
    """只看畫面,把引擎的建議投進郵箱。

    自己帶一個 :class:`TableWorker` 而不是共用放銃分析那一個:兩個功能各自開關,
    而共用的話關掉其中一個會把另一個的資料來源一起帶走。

    Args:
        bus: 結果往哪投。
        config: ROI 設定。
        engines: 要用的引擎。
        link: 畫面從哪來。
        skin: 牌面皮膚。
    """

    #: 給人看的「這份建議從哪來」。見 :attr:`~mia.live.table.TableWorker.SOURCE`。
    SOURCE = "圖像辨識"

    def __init__(
        self,
        bus: UpdateBus,
        *,
        config: RoiConfig,
        engines: Sequence[AIEngine],
        link: TableLink,
        skin: str = DEFAULT_SKIN,
        source_factory: Callable[[Callable[[int, Stream], None]], StreamSource] | None = None,
    ) -> None:
        super().__init__(name="vision-advice", daemon=True)
        self._bus = bus
        self._group = EngineGroup(engines)
        self._feeder = StreamFeeder(self._group)
        self._link = link
        self._lock = threading.Lock()
        self._latest: tuple[int, Stream] | None = None
        self._fresh = threading.Event()
        self._stop_event = threading.Event()
        # 危險度投到自己的郵箱:這一條只要事件流,放銃分析有自己的開關。
        self._table = (
            TableWorker(UpdateBus(), config=config, skin=skin, link=link, on_stream=self._offer)
            if source_factory is None
            else None
        )
        self._external = source_factory(self._offer) if source_factory is not None else None
        self.status = WorkerStatus("AI 建議")
        self.decisions = 0

    def _offer(self, kyoku: int, stream: Stream) -> None:
        with self._lock:
            self._latest = (kyoku, stream)
        self._fresh.set()

    def stop(self) -> None:
        self._stop_event.set()
        self._fresh.set()

    def run(self) -> None:
        self.status.alive = True
        try:
            self._run()
        except Exception as exc:  # noqa: BLE001 - 執行緒裡漏出來的例外只會被吞掉
            logger.exception("畫面建議的執行緒異常結束")
            self.status.say(f"AI 建議已停止:{exc}")
        finally:
            self.status.alive = False
            if self._table is not None:
                self._table.stop()
            if self._external is not None:
                self._external.stop()
            self._group.close()

    def _run(self) -> None:
        self.status.say("啟動引擎…")
        try:
            self._group.start()
        except EngineError as exc:
            self.status.say(f"引擎啟動失敗:{exc}")
            return
        self._bus.post(Advices(tuple(Advice(engine.name) for engine in self._group)))
        if self._external is not None:
            self._external.start()
        else:
            assert self._table is not None
            self._link.attach(self._table)
            self._table.start()
        self.status.say("等待對局開始")
        while not self._stop_event.is_set():
            self._fresh.wait(_IDLE)
            self._fresh.clear()
            with self._lock:
                latest = self._latest
                self._latest = None
            if latest is not None:
                self._feed(*latest)

    def _feed(self, kyoku: int, stream: Stream) -> None:
        self._log(stream)
        if stream.doubt is not None:
            # **要閉嘴。** 拿著對不上的局面給建議比沒有建議糟:使用者會照著打。
            self.status.say(f"事件流對不上,先不給建議:{stream.doubt}")
            self._bus.post(Advices(()))
            return
        self.status.say("等手牌" if stream.stalled else "")
        result = self._feeder.update(kyoku, stream.events)
        if result is None:
            return
        for name, reason in result.failures.items():
            self.status.say(f"{name} 掉隊 — {reason.splitlines()[0]}")
        if result.decisions:
            self.decisions += 1
            self._bus.post(Advices(self._group.resolve_follow_ups(result).advices))

    def _log(self, stream: Stream) -> None:
        """給 Log 視窗。對不上而不給建議時更要看得到,所以排在判斷之前。"""
        if stream.events:
            note = stream.doubt or ("等手牌" if stream.stalled else "")
            source = (
                f"{self.SOURCE} · {getattr(self._external, 'name', 'YOLO')}"
                if self._external is not None
                else self.SOURCE
            )
            self._bus.post(EventStream(source, _OWN_SEAT, stream.events, note))

    def __repr__(self) -> str:
        return (
            f"<VisionAdviceWorker alive={self.status.alive} decisions={self.decisions} "
            f"rewinds={self._feeder.rewinds}>"
        )
