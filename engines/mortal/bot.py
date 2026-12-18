"""Mortal 子程序端:一行 MJAI 事件進,一行動作出。

**這個檔案跑在 Python 3.12 的 ``engines/mortal/.venv`` 裡,不是主程式的 3.14。**
它 import torch 與 libriichi,主環境兩者都沒有,也裝不起來。父程序那一端是
``src/mia/engine/mortal.py``,那邊只組命令列,完全不碰這些套件。

執行方式(父程序會自動帶好參數,手動測試時可以直接跑)::

    engines/mortal/.venv/bin/python engines/mortal/bot.py \
        --seat 0 --weights models/mortal_298k.pth

不依賴 cwd。上游 ``mortal/`` 目錄裡的模組彼此用同層 import(``model``、
``engine``),``libriichi.so`` 也放在那裡,所以那個目錄要進 ``sys.path``
—— 這裡自己插,而不是要求呼叫端先 ``cd`` 過去。

**不 import 上游的 ``prelude``。** 它會 ``import torch.utils.tensorboard``,
連帶要求裝 tensorboard —— 那是訓練才需要的東西,推論用不到。它做的另外兩件事
裡,關掉警告沒有必要(警告本來就走 stderr,不會污染 stdout 上的協定);**把 stdio
設成 utf-8 則是必要的**,由 :func:`main` 自己做。父程序 ``encoding="utf-8"`` 只管
父程序那一端,子程序在 Windows 上照樣用系統語系編碼讀,見 :func:`main` 開頭。

與上游 ``mortal.py`` 的四個差異
-------------------------------
1. **握手**:載入權重要好幾秒,先送一行 ``hello`` 父程序才分得出「還在載入」
   與「已經死了」。
2. **每一行都回一行**:上游只在有動作時輸出,父程序無法區分「不需要動作」與
   「還在算」,只能等滿逾時。這裡不動作也回 ``{"type":"none"}``。
3. **例外轉成 JSON**:上游讓例外往上拋,父程序只會看到 stderr 上的 traceback
   與一個 returncode。這裡把它變成 ``{"type":"error","message":...}``,
   父程序可以指名道姓地報出是哪個引擎、在哪一手壞掉。
4. **座位由 ``start_game`` 決定**,``--seat`` 只是它到達之前的預設值。
   見下方 :func:`main` 的說明。

推論本身完全沒有改 —— 用的是上游的 ``MortalEngine`` 與 ``libriichi.mjai.Bot``。
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path

BOT_NAME = "mortal"

#: 上游 clone 的位置,相對於本檔案。libriichi.so 也在這裡面。
UPSTREAM = Path(__file__).resolve().parent / "Mortal" / "mortal"


def _emit(payload: dict) -> None:
    """往 stdout 送一行 JSON 並立刻 flush。

    flush 不能省。父程序是同步等回覆的,緩衝住就是雙方互等,表現出來會是
    一個沒有任何線索的逾時。
    """
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _seat_of(line: str) -> int | None:
    """若這一行是 ``start_game``,回傳它宣告的座位;否則 ``None``。

    刻意只認 ``start_game``:MJAI 事件的 ``actor`` 講的是「誰做了這件事」,
    不是「我是誰」,拿它當座位會每一手都換人。
    """
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(event, dict) or event.get("type") != "start_game":
        return None
    value = event.get("id")
    return value if isinstance(value, int) and 0 <= value <= 3 else None


def _peek_request(line: str) -> dict | None:
    """若這一行是試問 ``{"type": "peek", "event": {...}}``,回傳要問的那個事件;否則 ``None``。

    Raises:
        ValueError: 是試問,但沒有要問的事件。不能當一般事件送進真的 Bot。
    """
    try:
        message = json.loads(line)
    except ValueError:
        return None
    if not isinstance(message, dict) or message.get("type") != "peek":
        return None
    event = message.get("event")
    if not isinstance(event, dict):
        raise ValueError("peek 少了 event")
    return event


def _load(weights: str, seat: int, upstream: Path):
    """載入權重、組出 libriichi 的 Bot。回傳 ``(bot, 換座位用的工廠, 模型標籤)``。

    工廠一起回傳是為了讓 ``main`` 能在收到 ``start_game`` 時換座位而**不重載
    權重** —— ``Bot`` 的座位是建構參數,但 ``MortalEngine`` 與那 130MB 的權重
    與座位無關,沒有理由為了換座位再載一次。

    import 寫在函式內而非檔案開頭:torch 載入要好幾秒,失敗訊息也長,放在這裡
    才能被 :func:`main` 的 try 包住、轉成一行 JSON 送回父程序。開頭 import 的話
    父程序只會拿到 stderr 上的 traceback 與一個非零的 returncode。
    """
    sys.path.insert(0, str(upstream))

    import torch
    from engine import MortalEngine
    from libriichi.mjai import Bot
    from model import DQN, Brain

    state = torch.load(weights, weights_only=True, map_location=torch.device("cpu"))
    cfg = state["config"]
    version = cfg["control"].get("version", 1)
    num_blocks = cfg["resnet"]["num_blocks"]
    conv_channels = cfg["resnet"]["conv_channels"]

    if "tag" in state:
        tag = state["tag"]
    else:
        stamp = datetime.fromtimestamp(state["timestamp"], tz=UTC).strftime("%y%m%d%H")
        tag = f"mortal{version}-b{num_blocks}c{conv_channels}-t{stamp}"

    brain = Brain(version=version, num_blocks=num_blocks, conv_channels=conv_channels).eval()
    dqn = DQN(version=version).eval()
    brain.load_state_dict(state["mortal"])
    dqn.load_state_dict(state["current_dqn"])

    engine = MortalEngine(
        brain,
        dqn,
        version=version,
        is_oracle=False,
        device=torch.device("cpu"),
        enable_amp=False,
        # 快速評估會在「明顯只有一個選擇」時跳過網路推論。跳過的那些手就沒有
        # Q 值可以回報,而 UI 要靠 meta 解釋「為什麼這樣打」,所以關掉。
        # 代價是每手都跑一次網路,實測約 14 ms,可以接受。
        enable_quick_eval=False,
        enable_rule_based_agari_guard=True,
        name=BOT_NAME,
    )
    def make_bot(for_seat: int, stand_in=None):
        return Bot(stand_in or engine, for_seat)

    # 試問(:func:`_peek`)要拿真的模型包一層替身。
    make_bot.engine = engine
    return make_bot(seat), make_bot, tag


class _Replaying:
    """重播時不跑模型的 ``MortalEngine`` 替身,給 :func:`_peek` 的臨時 Bot 用。

    libriichi 的 ``Bot`` 在自己的決策點會叫 ``react_batch``,但局面只跟著事件走,不看自己
    回了什麼;重播過去那幾手的答案用不到,隨便回一個合法動作就好。``live`` 打開之後才交給
    真的模型,只有最後問的那一手跑網路。實測一局 141 個事件:照跑模型重播約 250 ms,不跑約
    30 ms,最後的答案相同。
    """

    def __init__(self, real) -> None:
        self.real = real
        self.live = False

    def __getattr__(self, name: str):
        return getattr(self.real, name)

    def react_batch(self, obs, masks, invisible_obs):
        if self.live:
            return self.real.react_batch(obs, masks, invisible_obs)
        actions = [next(i for i, ok in enumerate(mask) if ok) for mask in masks]
        q_out = [[0.0] * len(mask) for mask in masks]
        return actions, q_out, [[bool(ok) for ok in mask] for mask in masks], [True] * len(masks)


def _peek(make_bot, seat: int, history: list[str], event: dict):
    """問「如果接下來是 ``event``,你會怎麼做」,真的 Bot 完全不動。

    另外建一個臨時的 Bot(權重共用,不重載),重播這一局的歷史再送 ``event``,問完就丟掉。
    原本的做法是把事件送進真的 Bot、再整個子程序重開並重播來復原:光載權重就 0.5 秒,
    兩個風格一起補問「立直後切哪張」,立直建議要晚一兩秒以上才出來。
    """
    quick = _Replaying(make_bot.engine)
    shadow = make_bot(seat, quick)
    for line in history:
        shadow.react(line)
    quick.live = True
    return shadow.react(json.dumps(event, ensure_ascii=False, separators=(",", ":")))


def main() -> int:
    # 三條管線一律 UTF-8,與父程序那一端(subprocess_engine 的 encoding="utf-8")對齊。
    # Windows 上被接管線的 stdio 用系統語系編碼(繁中 cp950 + surrogateescape):父程序
    # 送來的中文被解成 surrogate,libriichi 轉回 UTF-8 時就丟「surrogates not allowed」,
    # 引擎被移出這一場,AI 建議只剩規則式基準。macOS 本來就是 UTF-8,所以沒發生過。
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Mortal MJAI bot(子程序端)")
    parser.add_argument(
        "--seat",
        type=int,
        default=0,
        choices=range(4),
        help="start_game 到達前的預設座位 0~3(即時模式下事件會覆蓋它)",
    )
    parser.add_argument("--weights", required=True, help="權重 .pth 的路徑")
    parser.add_argument(
        "--upstream",
        type=Path,
        default=UPSTREAM,
        help=f"上游 Mortal 的 mortal/ 目錄,預設 {UPSTREAM}",
    )
    args = parser.parse_args()

    try:
        bot, make_bot, tag = _load(args.weights, args.seat, args.upstream)
    except Exception as exc:  # noqa: BLE001 - 任何載入失敗都要讓父程序看得懂
        _emit({"type": "error", "message": f"載入失敗: {exc}", "traceback": traceback.format_exc()})
        return 1

    # peek:這個子程序看得懂 {"type": "peek", "event": ...}(見 _peek),父程序不必重開它來復原。
    _emit({"type": "hello", "name": BOT_NAME, "seat": args.seat, "detail": tag, "peek": True})

    seat = args.seat
    # 這一局(上一個 start_game 起)真的發生過的事件,試問時給臨時的 Bot 重播。
    history: list[str] = []
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue

        try:
            asked = _peek_request(line)
            reaction = _peek(make_bot, seat, history, asked) if asked is not None else None
        except Exception as exc:  # noqa: BLE001 - 問不到只是少一個後續,不能讓整場停掉
            _emit(
                {
                    "type": "error",
                    "message": f"peek 失敗: {exc}",
                    "traceback": traceback.format_exc(),
                }
            )
            continue
        if asked is not None:
            _emit(json.loads(reaction) if reaction else {"type": "none"})
            continue

        # 座位跟著 start_game 走,而不是只信 --seat。即時模式下父程序在事件流
        # 開始之前就得把引擎起好(載權重要時間,不能等到發牌那一刻才開始),
        # 那時還不知道自己坐哪;而連打兩場時座位幾乎一定會變。
        #
        # 每個 start_game 都重建,即使座位相同 —— libriichi 的 Bot 會不會在
        # 收到第二個 start_game 時自己歸零並未證實,而重建的成本只有一個
        # Python 物件(權重與 MortalEngine 原封不動留著),不值得去賭。
        new_seat = _seat_of(line)
        if new_seat is not None:
            seat = new_seat
            bot = make_bot(new_seat)
            history = []

        try:
            reaction = bot.react(line)
            history.append(line)
        except Exception as exc:  # noqa: BLE001 - 同上,一手算壞不該讓整場沒有訊息地結束
            _emit(
                {
                    "type": "error",
                    "message": f"react 失敗: {exc}",
                    "event": line[:500],
                    "traceback": traceback.format_exc(),
                }
            )
            continue
        # react 回 None 代表這一手不需要動作 —— 補一行 none,維持一進一出
        _emit(json.loads(reaction) if reaction else {"type": "none"})

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
