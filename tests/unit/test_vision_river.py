"""牌河:攤平成俯視圖,切格,再跟封包的標準答案對。

素材 ``table_full.jpg`` 是真實對局的一整張擷取畫面(2536x1608,牌桌矩形
2536x1430),四家牌河 15/17/17/16 張。答案不是目視判讀的,是同一時刻的封包
算出來的 —— 所以這一組測試量的是**真的準確率**,不是「看起來對不對」。

:data:`EXPECTED` 的來源:``data/recordings/20260801-110639`` 幀 12141,
與 ``data/gt/ws.jsonl`` 對齊(自己坐 2 號位)。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from mia.mjai.tiles import ms_to_mjai, normalize_red
from mia.utils.geometry import Rect
from mia.vision.tiles.classify import Match, TemplateSet, classify
from mia.vision.tiles.river import (
    CELL,
    CHECK_FACE_HEIGHT,
    COLUMNS,
    CONFIDENT,
    DEFAULT_CORNERS,
    FACE,
    OVERFLOW,
    ROWS,
    SEARCH_ABOVE,
    SEARCH_ABOVE_LAST,
    SEARCH_BELOW,
    SEATS,
    SIDEWAYS_FACE,
    SIDEWAYS_LEFT,
    SIDEWAYS_ROOM,
    SIDEWAYS_SHIFT,
    SLOTS,
    River,
    RiverView,
    call_banner,
    classify_river_tile,
    classify_sideways,
    face_size,
    find_sideways,
    is_face_up,
    read_river,
    row_end,
    search_window,
    settle_river_five,
    side_spill,
    sideways_face_size,
    sideways_shift,
    slot,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _hsv(hue: float, saturation: float, value: float) -> tuple[int, int, int]:
    """用 HSV 描述一個顏色,回傳 BGR。

    這一組測試講的全是色相與飽和度,直接寫 BGR 的話每個常數都要讀的人
    自己換算一次 —— 而換算錯了測試仍然會過,只是測到的不是原本要測的東西。
    """
    pixel = np.array([[[hue, saturation, value]]], dtype=np.uint8)
    b, g, r = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


#: 素材那一幀的牌桌矩形。錄製時 StableCalibrator 鎖定的結果。
TABLE = Rect(0, 174, 2536, 1430)

#: 封包算出來的四家牌河(看得見的那些,被鳴走的已經濾掉)。
EXPECTED = {
    "own": "N 1s F 8m C 8s 4p 8s E W S 2m 4m 9p 7p",
    "shimocha": "N C P 4s 2m 5p 8m 6s 7s 8p E W 9p 6m 7p 7m 1s",
    "toimen": "P S 1s 9m 2m 4p 2s E 5m 1s 3m 5p S 9m F 9s 8p",
    "kamicha": "9m 5s 2s 9s 8s W 9s 6s 3p C E 1m 1m W 9p 5m",
}


@pytest.fixture(scope="module")
def table_image() -> np.ndarray:
    image = cv2.imread(str(FIXTURES / "table_full.jpg"))
    assert image is not None, "讀不到 table_full.jpg"
    return image


@pytest.fixture(scope="module")
def templates() -> TemplateSet:
    return TemplateSet.load()


def _read(image: np.ndarray, seat: str, templates: TemplateSet) -> list[str]:
    """攤平 → 切格 → 分類,回傳 MJAI 記法(赤五已正規化成普通五)。"""
    flat = DEFAULT_CORNERS[seat].rectify(image, TABLE)
    river = read_river(flat)
    size = face_size()
    out = []
    for index in river.filled:
        match = classify_river_tile(search_window(flat, river.cells[index]), templates, size=size)
        out.append(normalize_red(ms_to_mjai(match.label)))
    return out


class TestRiverView:
    def test_the_quad_follows_the_table_rect(self) -> None:
        """角點是比例,所以換一個牌桌矩形就該整個跟著縮放。"""
        view = RiverView(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
        quad = view.quad(Rect(10, 20, 100, 200))
        assert quad.tolist() == [[10, 20], [110, 20], [110, 220], [10, 220]]

    def test_rectify_produces_the_canonical_grid(self, table_image: np.ndarray) -> None:
        """三列,再往下多一截給認牌的搜尋窗,往右多幾格給第三排接著長。格子的位置不變。"""
        flat = DEFAULT_CORNERS["own"].rectify(table_image, TABLE)
        assert flat.shape[:2] == (
            ROWS * CELL[1] + SEARCH_BELOW,
            (COLUMNS + OVERFLOW) * CELL[0] + SIDEWAYS_ROOM,
        )

    @pytest.mark.parametrize("seat", SEATS)
    def test_every_seat_has_corners(self, seat: str) -> None:
        assert len(DEFAULT_CORNERS[seat].corners) == 4

    def test_the_face_is_smaller_than_its_cell(self) -> None:
        """一格裡除了牌面還含著牌縫與相鄰牌的邊緣。"""
        width, height = face_size()
        assert 0 < width < CELL[0]
        assert 0 < height < CELL[1]


class TestReadRiver:
    @pytest.mark.parametrize("seat", SEATS)
    def test_the_tile_count_matches_the_packets(self, seat: str, table_image: np.ndarray) -> None:
        """數錯張數的後果比認錯牌嚴重 —— 少一格會讓後面整串索引往前位移,
        那一家就從「錯一張」變成「幾乎全錯」。
        """
        flat = DEFAULT_CORNERS[seat].rectify(table_image, TABLE)
        assert read_river(flat).count == len(EXPECTED[seat].split())

    @pytest.mark.parametrize("seat", SEATS)
    def test_a_real_river_is_contiguous(self, seat: str, table_image: np.ndarray) -> None:
        flat = DEFAULT_CORNERS[seat].rectify(table_image, TABLE)
        assert read_river(flat).is_plausible()

    def test_a_hole_in_the_middle_is_not_plausible(self) -> None:
        """牌河依序往後填,中間不會有洞 —— 有洞就是攤平歪了或抓在動畫中間。"""
        occupied = tuple([True, True, False, True] + [False] * 14)
        assert not River(cells=(), occupied=occupied).is_plausible()

    def test_an_empty_river_is_plausible(self) -> None:
        assert River(cells=(), occupied=(False,) * 18).is_plausible()

    def test_a_greyscale_image_is_refused(self) -> None:
        with pytest.raises(ValueError, match="BGR"):
            read_river(np.zeros((360, 540), dtype=np.uint8))


class TestAgainstThePackets:
    """**這一組是重點。** 答案來自封包,不是目視。"""

    @pytest.mark.parametrize(
        ("seat", "floor"),
        # 2026-10-29 模板改成 64x92 + 往下搜尋之後重量:15/15/15/15。
        # 下家從 17 掉到 15 —— 第三列兩格變成棄權(不是讀錯),見
        # ``test_the_perfect_seat_is_now_own``。其他三家持平或上升。
        [("own", 14), ("shimocha", 14), ("toimen", 14), ("kamicha", 14)],
    )
    def test_each_seat_reads_mostly_right(
        self, seat: str, floor: int, table_image: np.ndarray, templates: TemplateSet
    ) -> None:
        """門檻訂在實測值少一張 —— 釘住現況,又留一張的餘地給無害的波動。

        掉下來就是幾何或模板被動到了,而那是會靜靜發生的事。
        """
        truth = EXPECTED[seat].split()
        read = _read(table_image, seat, templates)
        right = sum(a == b for a, b in zip(read, truth, strict=False))
        assert right >= floor, f"{seat} 只對 {right}/{len(truth)}:\n  答案 {truth}\n  讀出 {read}"

    def test_the_whole_table_is_over_ninety_percent(
        self, table_image: np.ndarray, templates: TemplateSet
    ) -> None:
        """四家合計。實測 60/65 = 92.3%。"""
        right = total = 0
        for seat in SEATS:
            truth = EXPECTED[seat].split()
            read = _read(table_image, seat, templates)
            right += sum(a == b for a, b in zip(read, truth, strict=False))
            total += len(truth)
        assert right / total >= 0.90, f"{right}/{total}"

    def test_the_perfect_seat_is_now_own(
        self, table_image: np.ndarray, templates: TemplateSet
    ) -> None:
        """有一家全對 —— 證明這個方法的上限不是「差不多」。

        原本全對的是下家(17/17),自己是 14/15,錯的那張是 ``2m`` 讀成 ``1m``
        而且**有信心**。模板改成正確的高度之後(``FACE`` 的說明)自己變成
        15/15,下家第三列兩格的分數變低、變成棄權 —— 第三列的牌面落點與
        高度跟前兩列不同,新尺寸是照前兩列量的。整張圖原始正確數持平
        (60/65),有信心的錯 1 → 0。
        """
        assert _read(table_image, "own", templates) == EXPECTED["own"].split()

    def test_confident_reads_are_rarely_wrong(
        self, table_image: np.ndarray, templates: TemplateSet
    ) -> None:
        """靜默錯誤:有信心卻認錯。那是自檢攔不住、只有人工確認擋得住的那一格。

        實測四家合計 54 張有信心、**0 張錯**(加上兩個尺度的覆核之前是
        56 張有信心、2 張錯 —— 那兩張都是 ``2m`` 被讀成 ``1m``)。

        留 1 張的餘地,因為這裡釘的是「幾乎不會錯」,不是「這一幀剛好全對」。
        """
        silent = 0
        for seat in SEATS:
            truth = EXPECTED[seat].split()
            flat = DEFAULT_CORNERS[seat].rectify(table_image, TABLE)
            river = read_river(flat)
            size = face_size()
            for position, index in enumerate(river.filled):
                if position >= len(truth):
                    continue
                match = classify_river_tile(
                    search_window(flat, river.cells[index]), templates, size=size
                )
                if match.is_confident and normalize_red(ms_to_mjai(match.label)) != truth[position]:
                    silent += 1
        assert silent <= 1, f"靜默錯誤 {silent} 張"


class TestOccupancyUsesTheFaceOnly:
    """有無判斷只看格子正中央那一塊,不是整格。

    一格比一張牌大一圈(FACE 是 0.72 x 0.70),所以一格裝著一張牌時另外一半
    是桌布,整格取中位數會落在牌與桌布之間。實測一局開頭河裡只有一張牌時,
    那一格整格的中位亮度是 97,而門檻是 110 —— 判成空的。

    症狀是「每局開頭的幀全部被拒絕」:own 的採用率因此只有 48.3%,
    改看牌面之後是 89.0%。
    """

    def test_a_lone_tile_in_a_wide_cell_is_still_found(self) -> None:
        """牌只佔一格的一半,但它在正中央 —— 要數得到。"""
        from mia.vision.tiles.river import CELL, face_size

        flat = np.full((ROWS * CELL[1], COLUMNS * CELL[0], 3), 70, dtype=np.uint8)
        face_w, face_h = face_size()
        x = (CELL[0] - face_w) // 2
        y = (CELL[1] - face_h) // 2
        flat[y : y + face_h, x : x + face_w] = 210

        river = read_river(flat)
        assert river.count == 1
        assert river.filled == (0,)

    def test_brightness_only_at_the_edges_is_not_a_tile(self) -> None:
        """格子邊緣的亮東西(鄰桌的牌、UI)不該被當成一張牌。"""
        from mia.vision.tiles.river import CELL

        flat = np.full((ROWS * CELL[1], COLUMNS * CELL[0], 3), 70, dtype=np.uint8)
        flat[0 : CELL[1] // 8, 0 : CELL[0]] = 210  # 只有上緣一條

        assert read_river(flat).count == 0


class TestTileBacksAreNotDiscards:
    """牌背不是捨牌。

    牌背是橘色的,亮度跟牌面一樣高,所以只看亮度分不出來。而河的末端常常會
    出現一張牌背 —— 實測上家有 43% 的幀因此多讀一張,一律在結尾。

    它傷的不是準確率(多出來那張分數低,過不了信心門檻),是**採用率**:
    張數一錯,那一家整幀就被拒絕。上家的採用率因此只有 56.9%,
    加上這道檢查之後是 96.7%。
    """

    def _flat(self, colour: tuple[int, int, int]) -> np.ndarray:
        from mia.vision.tiles.river import CELL, face_size

        flat = np.full((ROWS * CELL[1], COLUMNS * CELL[0], 3), 70, dtype=np.uint8)
        face_w, face_h = face_size()
        x = (CELL[0] - face_w) // 2
        y = (CELL[1] - face_h) // 2
        flat[y : y + face_h, x : x + face_w] = colour
        return flat

    def test_an_ivory_face_counts(self) -> None:
        """牌面幾乎沒有飽和度 —— 實測中位 4。"""
        assert read_river(self._flat((208, 212, 210))).count == 1

    def test_an_orange_back_does_not(self) -> None:
        """牌背亮但很橘 —— 實測中位飽和度 126。"""
        assert read_river(self._flat((40, 150, 230))).count == 0

    def test_a_yellow_green_back_does_not_either(self) -> None:
        """牌背在四家的光照下偏得比想像中多。

        實測上家「結尾多一張」的那一格(35 幀):色相中位 55,5~95 百分位
        42~82 —— 已經是黃綠色而不是橘。色相帶只框到 40 的話那些全部漏過去,
        上家的採用率從 96.7% 掉回 88.5%。
        """
        assert read_river(self._flat(_hsv(55, 73, 145))).count == 0

    def test_a_blue_haku_counts(self) -> None:
        """**白板在牌河裡是淺藍色的,不是白的。**

        它平躺著,而牌桌的藍光打在一張完全空白的牌面上就是這個結果。實測
        (2560x1614 的畫面,三家各一張)亮度 176、飽和度 79、色相 104 ——
        飽和度已經高過牌背的門檻 70,所以原本的規則把它判成「這格沒有牌」,
        牌河中間破一個洞,那一家整幀被丟掉。

        分類器本身完全沒問題:同一格強制去認,回的是白板 0.95 分、
        差距 0.68。壞掉的只有「這格有沒有牌」。
        """
        assert read_river(self._flat(_hsv(104, 79, 176))).count == 1

    def test_hue_only_matters_when_saturated(self) -> None:
        """飽和度低的時候色相是雜訊 —— 一塊近乎無彩的象牙色,色相是哪個值
        都不奇怪。實測一般牌面的色相就落在 30 附近(橘色那一段),
        而它們當然是牌。
        """
        assert read_river(self._flat(_hsv(30, 6, 200))).count == 1


class TestTheCallPromptGlow:
    """自己能鳴的牌被框上一圈淡綠色的光,光溢到下一格。那一格不是牌。"""

    def _flat(self, *, glow: bool) -> np.ndarray:
        flat = np.full((ROWS * CELL[1], COLUMNS * CELL[0], 3), 70, dtype=np.uint8)
        face_w, face_h = face_size()
        x = (CELL[0] - face_w) // 2
        y = (CELL[1] - face_h) // 2
        flat[y : y + face_h, x : x + face_w] = 210
        if glow:
            # 第二格:被照亮的桌布(藍、剛好過亮度門檻),左緣與上緣一條淡綠色的光。
            left = CELL[0]
            flat[:, left : left + CELL[0]] = _hsv(108, 121, 160)
            flat[:, left : left + 25] = _hsv(70, 66, 230)
            flat[:30, left : left + CELL[0]] = _hsv(70, 66, 230)
        return flat

    def test_the_glow_is_not_a_tile(self) -> None:
        assert read_river(self._flat(glow=True)).count == 1

    def test_a_tile_lit_all_over_is_still_a_tile(self) -> None:
        """和了、立直的白光把整張牌照亮:淡綠能到五成,但亮的佔滿整格。"""
        flat = self._flat(glow=False)
        face_w, face_h = face_size()
        x = CELL[0] + (CELL[0] - face_w) // 2
        y = (CELL[1] - face_h) // 2
        flat[y : y + face_h, x : x + face_w] = _hsv(70, 40, 230)
        flat[y : y + face_h // 2, x : x + face_w] = 220
        assert read_river(flat).count == 2


class TestTheThirdRowGrows:
    """雀魂不開第四排,第 19 張起接在第三排後面。

    真人東三局下家打了 20 張,只切 18 格時最後兩張整張看不到。電腦場 132 局也有 23 家次
    打超過 18 張。
    """

    def _flat(
        self, slots: range | tuple[int, ...], *, columns: int = COLUMNS + OVERFLOW
    ) -> np.ndarray:
        flat = np.full((ROWS * CELL[1], columns * CELL[0], 3), 70, dtype=np.uint8)
        face_w, face_h = face_size()
        for index in slots:
            column, row = slot(index)
            x = column * CELL[0] + (CELL[0] - face_w) // 2
            y = row * CELL[1] + (CELL[1] - face_h) // 2
            flat[y : y + face_h, x : x + face_w] = 210
        return flat

    def test_the_slots_after_18_stay_on_the_third_row(self) -> None:
        assert slot(17) == (5, 2)
        assert slot(18) == (6, 2)
        assert slot(SLOTS - 1) == (COLUMNS + OVERFLOW - 1, ROWS - 1)
        assert row_end(5) == 5
        assert row_end(12) == SLOTS - 1

    def test_twenty_tiles_are_all_counted(self) -> None:
        river = read_river(self._flat(range(20)))
        assert river.count == 20
        assert river.is_plausible()

    def test_something_far_out_is_not_a_tile(self) -> None:
        """延伸的那一帶已經不是牌河:上家那邊再過去是自家的頭像。前一格沒牌就不算,
        不然那一家會破一個洞,整幀被丟掉。
        """
        river = read_river(self._flat((*range(18), SLOTS - 1)))
        assert river.count == 18
        assert river.is_plausible()

    def test_a_narrow_image_reads_only_18(self) -> None:
        """攤平圖沒有延伸的那一段(舊的寬度)就只讀 18 格,不會切到圖外面。"""
        river = read_river(self._flat(range(20), columns=COLUMNS))
        assert river.count == 18
        assert len(river.cells) == SLOTS

    def test_a_sideways_tile_on_the_third_row_pushes_the_overflow_too(self) -> None:
        plain = read_river(self._flat(range(20)))
        moved = read_river(self._flat(range(20)), sideways=14)
        shifts = [b.x - a.x for a, b in zip(plain.cells, moved.cells, strict=True)]
        assert shifts == [0] * 15 + [sideways_shift()] * (SLOTS - 15)


class TestTwoScalesMustAgree:
    """同一格用兩個模板高度各認一次,答案不一樣就棄權。

    擋的是**門檻擋不住的那一種錯**:``2m`` 在 0.70 的高度下有三分之二被讀成
    ``1m``,而且錯的那個分數還比對的高(0.692 vs 0.670)—— 調門檻只會把對的
    一起擋掉。模板拉高到 0.73 時 ``2m`` 就對了,但其他牌開始變差,所以沒有
    一個高度兩邊都好。

    那就不要選邊。尺度是這裡的干擾參數,而「換個尺度答案就變了」本身就是
    不可信的證據。實測 own 的靜默錯誤 2.09% → 0.16%,合計 0.65% → 0.18%,
    代價是多 0.93 個百分點的棄權。
    """

    def test_the_two_heights_really_differ(self) -> None:
        """兩個高度一樣的話整個覆核就是空轉 —— 而且不會有任何症狀。"""
        assert round(CHECK_FACE_HEIGHT * CELL[1]) != round(FACE[1] * CELL[1])

    def test_agreement_passes_the_match_through(
        self, table_image: np.ndarray, templates: TemplateSet
    ) -> None:
        """兩邊同意時回傳的就是原本那個 Match,不打任何折扣。"""
        flat = DEFAULT_CORNERS["shimocha"].rectify(table_image, TABLE)
        river = read_river(flat)
        size = face_size()
        agreed = 0
        for index in river.filled:
            cell = search_window(flat, river.cells[index])
            checked = classify_river_tile(cell, templates, size=size)
            # 基準要用**同一組參數** —— 牌河是開 merge_red 的(赤五與普通五
            # 在這裡等價)。拿沒開的去比,差的是次高分的挑法,不是覆核。
            plain = classify(cell, templates, size=size, merge_red=True)
            if checked.runner_up_score != checked.score:
                assert checked == plain
                agreed += 1
        assert agreed, "整家都不一致的話,這個測試什麼都沒驗到"

    def test_disagreement_cannot_be_confident(
        self, table_image: np.ndarray, templates: TemplateSet
    ) -> None:
        """不一致時差距歸零 —— 任何門檻都過不了,不是只有現行這組。"""
        flat = DEFAULT_CORNERS["own"].rectify(table_image, TABLE)
        river = read_river(flat)
        size = face_size()
        for index in river.filled:
            cell = search_window(flat, river.cells[index])
            checked = classify_river_tile(cell, templates, size=size)
            if checked.runner_up_score == checked.score:
                assert checked.margin == 0.0
                assert not checked.is_confident

    def test_the_second_height_scales_with_the_cell(
        self, table_image: np.ndarray, templates: TemplateSet
    ) -> None:
        """呼叫端給別的 size 時,第二個尺度要跟著按比例走。

        硬套 :data:`CELL` 會讓兩個尺度的相對關係跑掉,而症狀是「覆核好像
        沒在運作」—— 那不會有任何錯誤訊息。
        """
        flat = DEFAULT_CORNERS["own"].rectify(table_image, TABLE)
        cell = search_window(flat, read_river(flat).cells[0])
        half = (face_size()[0] // 2, face_size()[1] // 2)
        # 只要不拋錯、而且確實跑了兩次就夠 —— 第二個尺度若按 CELL 算,
        # 這裡會拿到一個比格子還大的模板而拿不到結果。
        assert classify_river_tile(cell, templates, size=half).label


class TestTheSidewaysReachTile:
    """立直的宣言牌橫躺著,而格線是固定等寬的。

    素材那一幀剛好有一張:對家第 8 格的 ``5m``。另外三家沒有 —— 所以同一張
    圖同時是正例與負例,而負例是這裡真正要守的東西(用寬度判斷的三次嘗試
    全是被假陽殺掉的,不是被漏抓殺掉的)。
    """

    def _flat(self, image: np.ndarray, seat: str = "toimen") -> np.ndarray:
        return DEFAULT_CORNERS[seat].rectify(image, TABLE)

    #: 對家的橫放牌尺度。角點決定攤平後的水平比例,宣言牌的尺寸要跟著換。
    SCALE = DEFAULT_CORNERS["toimen"].sideways_scale

    def test_it_finds_the_one_sideways_tile_and_nothing_else(
        self, table_image: np.ndarray, templates: TemplateSet
    ) -> None:
        found = {
            seat: find_sideways(
                self._flat(table_image, seat),
                templates,
                scale=DEFAULT_CORNERS[seat].sideways_scale,
            )
            for seat in SEATS
        }
        assert found == {"own": None, "shimocha": None, "toimen": 8, "kamicha": None}

    def test_the_tile_itself_needs_the_rotated_templates(
        self, table_image: np.ndarray, templates: TemplateSet
    ) -> None:
        """直放模板問錯了問題 —— 它沒有直放。

        實測兩份錄影 28 格:直放的正確率 0.0%、有信心 0 張。
        """
        flat = self._flat(table_image)
        river = read_river(flat)
        upright = classify_river_tile(
            search_window(flat, river.cells[8]), templates, size=face_size()
        )
        rotated = classify_sideways(flat, 8, templates, scale=self.SCALE)
        want = EXPECTED["toimen"].split()[8]
        assert normalize_red(ms_to_mjai(upright.label)) != want
        assert normalize_red(ms_to_mjai(rotated.label)) == want

    def test_the_rotated_read_never_claims_confidence(
        self, table_image: np.ndarray, templates: TemplateSet
    ) -> None:
        """認對了,但**刻意**不敢說有把握。

        這不是因為分數不夠 —— 尺寸量對之後分數有 0.65~0.81,過得了門檻。
        是因為它在那個狀態下開始有信心地講錯話:舊素材那張 2m 被認成 1m,
        22 格裡 10 格有信心、靜默錯誤 100%。

        而證據量差三個數量級:直放的門檻掃過 1921 幀,橫放總共只有 4 張
        不同的宣言牌。四張牌不足以讓一個讀數有資格宣稱把握。

        **要放寬這一條,先拿出更多宣言牌的樣本。** 不要因為分數看起來夠高
        就把歸零那一行刪掉。
        """
        match = classify_sideways(self._flat(table_image), 8, templates, scale=self.SCALE)
        assert match.score >= 0.60, "分數本身是夠的 —— 棄權是刻意的,不是分數不足"
        assert match.margin == 0.0
        assert not match.is_confident

    def test_the_rotated_size_is_not_a_swap_of_the_upright_one(self) -> None:
        """躺下來之後透視壓縮的軸也換了,長寬比不是交換的關係。

        第一版就是寫成交換(0.70 x 0.72),四張宣言牌的分數全落在 0.53 附近,
        **全部過不了 0.60**。量出來的是 1.22 x 0.49 —— 寬得多、矮得多。
        """
        swapped = (FACE[1], FACE[0])
        assert swapped != SIDEWAYS_FACE
        assert SIDEWAYS_FACE[0] / SIDEWAYS_FACE[1] > 2.0
        assert sideways_face_size((90, 120)) == (110, 59)

    def test_the_scale_only_narrows_it(self) -> None:
        """角點換了,改變的是攤平後的**水平**比例 —— 高度不動。"""
        assert sideways_face_size((90, 120), 0.875) == (96, 59)
        assert sideways_shift(0.875) == round(SIDEWAYS_SHIFT * 0.875)

    def test_shifting_fixes_the_tile_after_it(
        self, table_image: np.ndarray, templates: TemplateSet
    ) -> None:
        """宣言牌把同一列後面的牌往右推,不讓開就認錯。

        第 9 格:不挪讀成 ``4s``,挪了讀成 ``1s``(答案)。
        """
        flat = self._flat(table_image)
        want = EXPECTED["toimen"].split()[9]
        size = face_size()
        got = []
        for sideways in (None, 8):
            river = read_river(flat, sideways=sideways, scale=self.SCALE)
            match = classify_river_tile(
                search_window(flat, river.cells[9]), templates, size=size
            )
            got.append(normalize_red(ms_to_mjai(match.label)))
        assert got[0] != want
        assert got[1] == want

    def test_the_tile_pushed_out_abstains_instead_of_leaving_a_hole(
        self, table_image: np.ndarray
    ) -> None:
        """被推出四邊形的那一格要說「讀不到」,不能說「沒牌」。

        一列裡有橫放牌的時候,那一列的物理寬度超過六格 —— 最後一格真的在
        攤平用的四邊形外面。說它沒牌會讓牌河破洞,而洞會讓
        :meth:`River.is_plausible` 把**整家這一幀**丟掉:實測舊素材 10 次、
        新素材 5 次,全在立直之後。那是用扔掉整家去換宣言牌之後的正確率。
        """
        narrow = self._flat(table_image)[:, : COLUMNS * CELL[0]]
        river = read_river(narrow, sideways=8, scale=self.SCALE)
        assert river.clipped == (11,)
        assert river.count == len(EXPECTED["toimen"].split())
        assert river.is_plausible()

    def test_the_room_on_the_right_keeps_the_pushed_tile_readable(
        self, table_image: np.ndarray
    ) -> None:
        """被推出第 6 格的牌還在攤平圖裡,不必棄權。"""
        river = read_river(self._flat(table_image), sideways=8, scale=self.SCALE)
        assert river.clipped == ()
        assert river.count == len(EXPECTED["toimen"].split())

    def test_the_shift_stays_inside_its_row(self, table_image: np.ndarray) -> None:
        """只推同一列、在它後面的格子。下一列從頭排,不受影響。"""
        plain = read_river(self._flat(table_image))
        moved = read_river(self._flat(table_image), sideways=8, scale=self.SCALE)
        shifts = [b.x - a.x for a, b in zip(plain.cells, moved.cells, strict=True)]
        push = sideways_shift(self.SCALE)
        assert shifts == [0] * 9 + [push] * 3 + [0] * (SLOTS - 12)

    def test_a_river_without_a_sideways_tile_is_untouched(
        self, table_image: np.ndarray
    ) -> None:
        """``sideways=None`` 要跟完全沒有這個功能之前一模一樣。"""
        flat = self._flat(table_image, "own")
        river = read_river(flat, sideways=None)
        assert river.clipped == ()
        assert river.sideways is None
        assert [c.x for c in river.cells[:6]] == [i * CELL[0] for i in range(6)]


class TestTheRotatedTemplates:
    def test_they_turn_counterclockwise(self, templates: TemplateSet) -> None:
        """方向是量出來的,不是猜的。

        第一次比對只試了順時針,分數全是雜訊 —— 而我把那份雜訊當成「訊號
        方向相反」讀了一輪。逆時針才是雀魂宣言牌躺的方向。
        """
        label = templates.labels[0]
        upright = templates.scaled((40, 60))
        rotated = templates.rotated().scaled((60, 40))
        original = dict(upright)[label]
        turned = dict(rotated)[label]
        assert turned.shape[:2] == (40, 60)
        # 逆時針轉回去要等於原圖(縮放是分別做的,所以比形狀與一兩個角落)。
        back = cv2.rotate(turned, cv2.ROTATE_90_CLOCKWISE)
        assert back.shape[:2] == original.shape[:2]

    def test_the_rotation_is_cached(self, templates: TemplateSet) -> None:
        """每一幀的每一格都會問一次 —— 37 張影像不該每次重轉。"""
        assert templates.rotated() is templates.rotated()


def test_a_red_five_is_not_a_tile_back() -> None:
    """赤 5 筒的中位色相落在牌背上,實際畫面裁下來的一格。"""
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    face = cv2.imread(str(fixtures / "river_red_5p_face.png"))
    assert is_face_up(face)


@pytest.mark.parametrize("name", ["river_red_5p_face_own.png", "river_red_5p_face_dim.png"])
def test_a_red_five_with_less_red_is_still_a_tile(name: str) -> None:
    """有無判斷那一塊比裁過的牌面大,赤 5 筒的紅墨只有 0.5~0.6,過不了 ``WHOLE_RED``。

    兩張都是錄影裡被當成牌背的那一格(091423 東1局5本場自己的河空了 9 秒)。
    """
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    face = cv2.imread(str(fixtures / name))
    assert face is not None
    assert is_face_up(face)


class TestTheUpperSeatLeansLeft:
    """上家最後一欄的牌比格線偏左。實測那一欄 26/33,其他位置 94~100%。"""

    def test_the_seats_that_need_it(self) -> None:
        """上家與對家往左、下家往右,自己不必。各家量過的,見 ``DEFAULT_CORNERS``。"""
        assert DEFAULT_CORNERS["kamicha"].left_slack > 0
        assert DEFAULT_CORNERS["toimen"].left_slack > 0
        assert DEFAULT_CORNERS["shimocha"].right_slack > 0
        assert DEFAULT_CORNERS["own"].left_slack == DEFAULT_CORNERS["own"].right_slack == 0

    def test_the_window_grows_to_the_left(self) -> None:
        flat = np.zeros((390, 580, 3), np.uint8)
        rect = Rect(450, 120, 90, 120)
        plain = search_window(flat, rect)
        wide = search_window(flat, rect, left=8)
        assert wide.shape[1] == plain.shape[1] + 8
        assert wide.shape[0] == plain.shape[0]

    def test_it_stops_at_the_edge(self) -> None:
        flat = np.zeros((390, 580, 3), np.uint8)
        assert search_window(flat, Rect(0, 0, 90, 120), left=8).shape[1] == 90

    def test_the_window_grows_to_the_right(self) -> None:
        flat = np.zeros((390, 580, 3), np.uint8)
        rect = Rect(90, 0, 90, 120)
        assert search_window(flat, rect, right=6).shape[1] == search_window(flat, rect).shape[1] + 6
        assert search_window(flat, Rect(490, 0, 90, 120), right=6).shape[1] == 90


def test_a_five_of_bamboo_leaning_right_on_the_lower_seat(templates: TemplateSet) -> None:
    """下家第一排第二格的 5 索比格線偏右,窗不放寬的話右邊那排被切掉,讀成 2 索。
    實際畫面裁下來的一格,已經含往右放寬的 6 像素。"""
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    window = cv2.imread(str(fixtures / "river_5s_shimocha_right_edge.png"))
    size = face_size(seat="shimocha")
    slack = DEFAULT_CORNERS["shimocha"].right_slack
    assert classify_river_tile(window, templates, size=size).label == "5s"
    assert classify_river_tile(window[:, :-slack], templates, size=size).label != "5s"


class TestSidewaysSizes:
    def test_the_far_seats_are_smaller(self) -> None:
        """共用一個尺寸時對家只對 4/11:離鏡頭越遠,橫放的牌越小。"""
        near = DEFAULT_CORNERS["shimocha"].sideways_size
        for seat in ("toimen", "kamicha"):
            assert DEFAULT_CORNERS[seat].sideways_size[0] < near[0]

    def test_a_size_can_be_given(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[tuple[int, int]] = []

        def spy(_: object, __: object, *, size: tuple[int, int]) -> Match:
            seen.append(size)
            return Match("1m", 0.8, "2m", 0.2)

        monkeypatch.setattr("mia.vision.tiles.river.classify", spy)
        flat = np.zeros((390, 580, 3), np.uint8)
        classify_sideways(flat, 0, _Rotated(), size=(88, 63))
        assert seen == [(88, 63)]


class TestSidewaysLooksLeft:
    """橫放的牌左緣比格線偏左,認是哪一張時搜尋窗要往左多看。見 ``SIDEWAYS_LEFT``。"""

    def test_a_declared_three_man_on_the_upper_seat(self) -> None:
        """實測上家第一列最後一格的宣言牌:窗從格線開始時讀成一萬(0.55)。

        圖是攤平後的河,只留第一列那一段。
        """
        flat = cv2.imread(str(FIXTURES / "river_sideways_3m_kamicha.png"))
        assert flat is not None
        templates = TemplateSet.load_river()
        size = DEFAULT_CORNERS["kamicha"].sideways_size
        assert classify_sideways(flat, 5, templates, size=size).label == "3m"

    def test_the_window_starts_left_of_the_cell(self, monkeypatch: pytest.MonkeyPatch) -> None:
        widths: list[int] = []

        def spy(patch: np.ndarray, __: object, *, size: tuple[int, int]) -> Match:  # noqa: ARG001
            widths.append(patch.shape[1])
            return Match("3m", 0.8, "2m", 0.2)

        monkeypatch.setattr("mia.vision.tiles.river.classify", spy)
        flat = np.zeros((390, 580, 3), np.uint8)
        classify_sideways(flat, 2, _Rotated())
        classify_sideways(flat, 0, _Rotated())
        full = round(CELL[0] * 1.4)
        assert widths == [full + SIDEWAYS_LEFT, full]  # 第一欄左邊沒有東西可以看


class TestSidewaysRedFive:
    """橫放的宣言牌赤不赤看顏色,與直放的一樣。

    使用者實打:下家宣言打赤五萬,事件流寫成普通五萬。赤五與普通五圖案一樣,只照模板選會
    選到圖案最像的那張。這裡拿普通五的牌面把墨水塗紅:圖案最像普通五,只有顏色說是赤五。
    """

    @pytest.mark.parametrize("suit", ["m", "p", "s"])
    def test_red_ink_makes_it_red(self, suit: str) -> None:
        templates = TemplateSet.load_river()
        size = DEFAULT_CORNERS["toimen"].sideways_size
        face = dict(templates.rotated().scaled(size))[f"5{suit}"].copy()
        hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)
        red = face.copy()
        red[hsv[:, :, 2] < 150] = (40, 40, 200)
        for drawn, label in ((face, f"5{suit}"), (red, f"0{suit}")):
            flat = np.full((300, 600, 3), (140, 90, 40), np.uint8)  # 桌布
            # 第二列第一格(6)的搜尋窗從 y=112 開始。
            flat[132 : 132 + drawn.shape[0], 8 : 8 + drawn.shape[1]] = drawn
            assert classify_sideways(flat, 6, templates, size=size).label == label

    def test_a_clipped_red_five_is_still_a_red_five(self) -> None:
        """053001 南4局2本場對家列首的宣言牌(封包 5mr):橫放的牌凸出格線,攤平的圖從格線
        裁起,「伍」被切掉一半,剩下的比成一萬。整張紅的只可能是赤五或中。"""
        patch = cv2.imread(str(FIXTURES / "riichi_red_5m_toimen_clipped.png"))
        assert patch is not None
        flat = np.zeros((300, 250, 3), dtype=np.uint8)
        # 第二列第一格的搜尋窗從 y=112 開始,與 TestSidewaysTwoMan 一樣。
        flat[112 : 112 + patch.shape[0], : patch.shape[1]] = patch
        templates = TemplateSet.load_river()
        size = DEFAULT_CORNERS["toimen"].sideways_size
        assert classify_sideways(flat, 6, templates, size=size).label == "0m"


class TestSidewaysTwoMan:
    """真實立直牌的搜尋窗,只含牌面與桌布,答案由同場封包核對。

    二萬分別取自 CPU 錄影 011937 第 10 局、151745 第 9 局、155238 第 13 局;
    原本全部猜成一萬。保留一張真正的一萬作反例。
    """

    @pytest.fixture
    def river_templates(self) -> TemplateSet:
        """即時路徑辨識橫放牌時用的是牌河模板,包含真實牌面的版本。"""
        return TemplateSet.load_river()

    @pytest.mark.parametrize(
        ("filename", "seat"),
        [
            ("riichi_2m_toimen.png", "toimen"),
            ("riichi_2m_kamicha.png", "kamicha"),
            ("riichi_2m_toimen_later.png", "toimen"),
        ],
    )
    def test_two_strokes_are_not_one(
        self, filename: str, seat: str, river_templates: TemplateSet
    ) -> None:
        patch = cv2.imread(str(FIXTURES / filename))
        assert patch is not None
        flat = np.zeros((300, 250, 3), dtype=np.uint8)
        # 第二列第一格的搜尋窗從 y=112 開始,包含格子上方的 8 像素。
        flat[112 : 112 + patch.shape[0], : patch.shape[1]] = patch
        match = classify_sideways(
            flat, 6, river_templates, size=DEFAULT_CORNERS[seat].sideways_size
        )
        assert match.label == "2m"
        assert match.margin == 0.0
        assert not match.is_confident

    def test_a_real_one_man_keeps_its_label(self, river_templates: TemplateSet) -> None:
        patch = cv2.imread(str(FIXTURES / "riichi_1m_own.png"))
        assert patch is not None
        match = classify_sideways(
            patch, 0, river_templates, size=DEFAULT_CORNERS["own"].sideways_size
        )
        assert match.label == "1m"
        assert not match.is_confident


@pytest.mark.parametrize(
    ("filename", "size", "label", "use_river"),
    [
        ("river_red_5m_kamicha_window.png", face_size(seat="kamicha"), "0m", True),
        # 自己第三列的這張是往上只看 8 像素時切的,牌面頂端不在圖裡,照當時的 66 x 78 比。
        ("river_plain_5m_own_window.png", (66, 78), "5m", False),
        ("river_red_5p_shimocha_window.png", face_size(seat="shimocha"), "0p", True),
    ],
)
def test_red_five_uses_the_matched_face(
    filename: str, size: tuple[int, int], label: str, use_river: bool
) -> None:
    """真實牌河的固定框曾經把赤五變普通五,也把普通五變成赤五。"""
    window = cv2.imread(str(FIXTURES / filename))
    assert window is not None
    templates = TemplateSet.load_river() if use_river else TemplateSet.load()
    match = classify_river_tile(window, templates, size=size)
    assert settle_river_five(window, match, templates, size=size) == label


class _Rotated:
    def rotated(self) -> _Rotated:
        return self

    @staticmethod
    def scaled(_: tuple[int, int]) -> list[tuple[str, np.ndarray]]:
        return []


class TestFaceSize:
    def test_only_the_far_seat_is_taller(self) -> None:
        assert face_size(seat="own") == face_size(seat="kamicha") == face_size() == (64, 92)
        assert face_size(seat="toimen") == (64, 104)


class TestLastRowSearch:
    """第三列的牌面頂端在格子上面,往上要多看一點。見 ``SEARCH_ABOVE_LAST``。"""

    def test_the_last_row_looks_further_up(self) -> None:
        flat = np.zeros((ROWS * CELL[1] + SEARCH_BELOW, COLUMNS * CELL[0], 3), np.uint8)
        last = Rect(CELL[0], 2 * CELL[1], *CELL)
        plain = search_window(flat, last)
        taller = search_window(flat, last, row=2)
        assert taller.shape[0] - plain.shape[0] == SEARCH_ABOVE_LAST - SEARCH_ABOVE
        assert taller.shape[1] == plain.shape[1]

    def test_other_rows_are_unchanged(self) -> None:
        flat = np.zeros((ROWS * CELL[1] + SEARCH_BELOW, COLUMNS * CELL[0], 3), np.uint8)
        for row in (0, 1):
            rect = Rect(CELL[0], row * CELL[1], *CELL)
            assert search_window(flat, rect, row=row).shape == search_window(flat, rect).shape

    def test_two_man_in_ones_own_last_row_is_not_read_as_one(self) -> None:
        """實測的一格:往上只看 8 像素、用矮的模板時,有把握地讀成一萬。

        圖是即時路徑切出來的搜尋窗(往上 24 像素),只有一張牌。
        """
        window = cv2.imread(str(FIXTURES / "river_own_row3_2m.png"))
        assert window is not None
        templates = TemplateSet.load()
        match = classify_river_tile(window, templates, size=face_size(seat="own"))
        assert match.label == "2m"
        assert match.score >= CONFIDENT[0] and match.margin >= CONFIDENT[1]

        before = classify_river_tile(
            window[SEARCH_ABOVE_LAST - SEARCH_ABOVE :], templates, size=(66, 78)
        )
        assert before.label == "1m"
        assert before.score >= CONFIDENT[0] and before.margin >= CONFIDENT[1]


class TestCallBanner:
    """別家鳴牌的特效字蓋在牌河上,那一格不是牌。圖是攤平後的一整格(錄影裡上家的第 1 格)。"""

    CELL = Rect(0, 0, *CELL)

    @pytest.mark.parametrize(
        "filename",
        [
            "river_banner_pon.png",  # 對家碰:青色的字
            "river_banner_chi.png",  # 對家吃:薄荷綠的字
        ],
    )
    def test_a_call_banner_is_not_a_tile(self, filename: str) -> None:
        cell = cv2.imread(str(FIXTURES / filename))
        assert cell is not None
        assert call_banner(cell, self.CELL)

    @pytest.mark.parametrize(
        "filename",
        [
            "river_cell_8p.png",
            "river_cell_chun.png",
            "river_cell_red5m.png",
            "river_spill_glow.png",  # 叫牌提示的淡綠光框
            "river_spill_hover.png",  # 滑鼠停在同種牌上,染成淡藍
        ],
    )
    def test_tiles_and_other_highlights_are_not_a_banner(self, filename: str) -> None:
        cell = cv2.imread(str(FIXTURES / filename))
        assert cell is not None
        assert not call_banner(cell, self.CELL)

    def test_haku_and_cloth_are_not_a_banner(self) -> None:
        """白板平躺著染上桌子的藍(色相 104、飽和度 79),與碰的青色最接近。"""
        haku = np.full((CELL[1], CELL[0], 3), _hsv(104, 79, 200), np.uint8)
        cloth = np.full((CELL[1], CELL[0], 3), _hsv(112, 139, 84), np.uint8)
        assert not call_banner(haku, self.CELL)
        assert not call_banner(cloth, self.CELL)


class TestSideSpill:
    """前一張牌被抬起來時,側面與光框溢進下一格,那一格不是牌。圖都是攤平後的一整格。"""

    CELL = Rect(0, 0, *CELL)

    @pytest.mark.parametrize(
        "filename",
        [
            "river_spill_glow.png",  # 自己能鳴的那張,外圍有淡綠色的光框
            "river_spill_hover.png",  # 滑鼠停在同種牌上,那張牌放大、染成淡藍
            "river_spill_lifted.png",  # 只看得到白色與橘色的側面
        ],
    )
    def test_the_side_of_a_lifted_neighbour_is_not_a_tile(self, filename: str) -> None:
        cell = cv2.imread(str(FIXTURES / filename))
        assert cell is not None
        assert side_spill(cell, self.CELL)

    @pytest.mark.parametrize(
        "filename",
        [
            "river_cell_8p.png",  # 畫滿圈的牌,牌面一半以上是深色
            "river_cell_chun.png",  # 紅字不是橘色的側面
            "river_cell_red5m.png",
        ],
    )
    def test_a_real_tile_is_kept(self, filename: str) -> None:
        cell = cv2.imread(str(FIXTURES / filename))
        assert cell is not None
        assert not side_spill(cell, self.CELL)

    def test_cloth_and_a_plain_face_are_not_spill(self) -> None:
        cloth = np.full((CELL[1], CELL[0], 3), _hsv(112, 139, 84), np.uint8)
        paper = np.full((CELL[1], CELL[0], 3), 225, np.uint8)
        assert not side_spill(cloth, self.CELL)
        assert not side_spill(paper, self.CELL)

    def test_a_side_with_a_tile_behind_it_is_kept(self) -> None:
        """河中間的牌被抬起來時,壓到的是後面真的牌:直條右邊是牌面,那一格照樣要讀。"""
        cell = np.full((CELL[1], CELL[0], 3), 225, np.uint8)
        cell[:, 14:26] = _hsv(15, 200, 220)
        assert not side_spill(cell, self.CELL)
        cell[:, 26:] = _hsv(112, 139, 84)
        assert side_spill(cell, self.CELL)
