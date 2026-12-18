"""讀出四家的牌河:攤平成俯視圖,再切成 6x3 的網格,第三排放不下的往後接。

與 :mod:`~mia.vision.tiles.hand` 的差別在於**牌是躺著的**。手牌立在自己面前,
正對鏡頭,所以一組固定比例的槽位就夠;牌河平躺在桌上,而鏡頭是斜的,四家
各在桌子的一邊 —— 同一張牌在上家與下家的河裡,在畫面上是兩個不同的形狀。

為什麼用 homography
-------------------
牌河的牌全部平躺,而且每張一樣厚,所以**四家的牌面落在同一個平面上**。
一個平面在針孔相機下的成像,正是 homography 的定義 —— 它不是「夠用的近似」,
它就是正確的模型。攤平之後每一格都是正面、直立、等大的牌面,
:func:`~mia.vision.tiles.classify.classify` 的模板一張都不用改。

旋轉也一併吃掉了:四個角點的**順序**決定攤平後的方向,所以不需要再對影像
轉 90/180/270 一次。角點依「遠左、遠右、近右、近左」排列,「遠近」是相對
那一家自己 —— 他的第一張捨牌落在遠排左邊。

走過的冤枉路
------------
一度以為近排的牌有梯形變形(單張牌內部的上緣被壓得比下緣扁),那會需要
逐格校正。實測牌面長寬比遠排 1.17、近排 1.18 —— 一樣,**那個變形不存在**。
真正的問題是整個網格的軸與影像的軸對不齊:own 的三排剛好是水平的,所以
「每排一組起點加間距」能走;側面兩家的排是斜的,同樣的模型套上去整排偏掉。

校正是搜出來的,不是量出來的
----------------------------
角點用座標下降搜,目標是「攤平之後有牌的格數 + 有信心的格數」。不用標準答案
—— 正確的攤平會讓整片**同時**變得有信心,錯的攤平是整片都勉強。

兩個目標函數的陷阱都踩過,都寫在 :data:`DEFAULT_CORNERS` 的說明裡。
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from mia.utils.geometry import Rect
from mia.vision.stats import median_u8
from mia.vision.tiles.classify import (
    WHOLE_RED,
    Match,
    TemplateSet,
    classify,
    red_ink,
    settle_five,
)

__all__ = [
    "CELL",
    "COLUMNS",
    "CONFIDENT",
    "DEFAULT_CORNERS",
    "FACE",
    "OVERFLOW",
    "ROWS",
    "SEARCH_ABOVE",
    "SEARCH_ABOVE_LAST",
    "SEARCH_BELOW",
    "SEATS",
    "SIDEWAYS_FACE",
    "SIDEWAYS_LEFT",
    "SIDEWAYS_SHIFT",
    "SLOTS",
    "River",
    "RiverView",
    "call_banner",
    "classify_river_tile",
    "classify_sideways",
    "face_coverage",
    "face_patch",
    "face_size",
    "find_sideways",
    "is_face_up",
    "read_river",
    "row_end",
    "search_window",
    "settle_river_five",
    "side_spill",
    "slot",
    "tile_masks",
]

#: 牌河的格數。雀魂固定 6 格一排、三排。
COLUMNS = 6
ROWS = 3

#: 第三排滿了之後,同一排往後接幾格。
#:
#: 雀魂不開第四排,第 19 張起接在第三排後面。別家一鳴牌,下一家就多摸幾次,所以一家打到
#: 19、20 張並不罕見:電腦場 132 局有 23 家次,真人東三局下家打了 20 張。只切 18 格時這
#: 幾張整張看不到,等於漏牌。
#:
#: 只接 3 格:上家的第三排往下長,第 10 格就碰到自家的頭像。電腦場最多 20 張,21 張夠用。
OVERFLOW = 3

#: 一家牌河最多讀幾格。
SLOTS = COLUMNS * ROWS + OVERFLOW


def slot(index: int) -> tuple[int, int]:
    """第幾格落在哪一 ``(欄, 列)``。第 18 格起是第三列的第 7 欄以後。"""
    row = min(index // COLUMNS, ROWS - 1)
    return index - row * COLUMNS, row


def row_end(index: int) -> int:
    """這一格所在那一列的最後一格。"""
    row = slot(index)[1]
    return SLOTS - 1 if row == ROWS - 1 else row * COLUMNS + COLUMNS - 1


def _row_columns(row: int) -> int:
    return COLUMNS + OVERFLOW if row == ROWS - 1 else COLUMNS


#: 四家,與 ``data/roi_ref/roi.yaml`` 的鍵一致。順序是**出牌順序** ——
#: 自己、下家、對家、上家。
SEATS = ("own", "shimocha", "toimen", "kamicha")

#: 攤平後一格的像素大小 ``(寬, 高)``。
#:
#: 這個比例不是牌的真實比例,是**量出來最好認的那個**。攤平的目標是讓模板
#: 對得上,不是還原物理尺寸 —— 模板本身就是斜著畫的貼圖,不是正投影。
CELL = (90, 120)

#: 攤平圖右邊多留幾像素。
#:
#: 橫放的宣言牌比一格寬,而同一列後面的牌會被它往右推。攤平圖只到第 6 格的話,宣言牌落在第 6
#: 格時連讀的窗都開不出來,被推出去的第 6 張則整張讀不到。一場 13 次立直有 3 次是這樣。
#: 第 6 格的窗要 1.4 格寬,所以多留 0.4 格多一點。
SIDEWAYS_ROOM = 40

#: 認牌用的模板,佔一格的比例 ``(寬, 高)``。即 64 x 92 像素。
#:
#: 原本是 0.72 x 0.70(65 x 84),那是「整體最佳」掃出來的 —— 但掃描時搜尋
#: 範圍就是格子本身,而牌面在格子裡**比格子低**:第一列的牌面頂端在格子
#: 下方約 30 像素處,真正的高度約 92,加起來超出格子。高的模板塞不下,
#: 掃描只好選一個塞得下的矮模板。被壓扁 9% 的模板讓「二」的兩橫間距對不上,
#: 一萬那一橫反而落在中間 —— 二萬在一份素材上**一次都沒認對過**,13.5%
#: 有信心地讀成一萬(``docs/cv_mjai.md`` §3.5)。
#:
#: 改成正確的高度,同時讓搜尋往下延伸(:data:`SEARCH_BELOW`)。兩份素材上
#: 量到的最佳尺寸一致(寬 64,高 92;對家 97~102),而**正確率與靜默錯誤
#: 同時改善** —— 不是門檻上的交換,是原本的幾何設定就錯了。
#:
#: ⚠ 只決定**模板**的大小。「這一格有沒有牌」看的是 :data:`_OCCUPANCY_FACE`,
#: 刻意不跟著動:張數判斷沒有問題,改它只會冒險。
FACE = (0.71, 0.77)

#: 這幾家的牌面比 :data:`FACE` 高幾倍。
#:
#: 對家離鏡頭最遠,攤平時被拉長。高度 92 → 104 平均分數網頁版 0.76 → 0.82、Steam 全螢幕
#: 0.67 → 0.80,Steam 有把握的格子 387 → 523 / 600。用 92 時實測四萬被認成中。
_TALLER = {"toimen": 1.13}

#: 認牌時搜尋窗往格子**下方**多看幾像素(以 :data:`CELL` 的高度為準)。
#:
#: 見 :data:`FACE`。牌面在格子裡的落點每一列不同(第一列約 30、第二列約 12、
#: 第三列 0),所以不能把格線整個往下挪 —— 那會讓第三列反過來被切掉。
#: 窗往下長,讓模板自己找落點,那正是 :func:`cv2.matchTemplate` 的工作。
#:
#: 攤平圖因此比三列高一截(:meth:`RiverView.rectify`)。平面往下自然延伸,
#: 不需要另外處理邊界。
SEARCH_BELOW = 30

#: 認牌時搜尋窗往格子**上方**多看幾像素。
#:
#: 第三列的牌面頂端貼著格子上緣(落點 0),差個幾像素就跑到格子上面去。窗只
#: 往下長的話,模板滑不上去,牌面頂端被切掉,而「二」被切掉上面那一橫就是
#: 「一」—— 校正素材下家第三列有一張二萬,在 49 張不重複影像裡**每一次**都
#: 有信心地讀成一萬(對手的河,所以是假現物)。往上看 8 像素之後同一格
#: 讀成二萬、分數 0.84。
#:
#: 曾經以為是第三列的牌面比較矮,把第三列的模板壓到 80 —— 錯誤是不見了,
#: 但那只是讓它從「有信心的一萬」變成「沒信心的一萬」,棄權而已。
#:
#: 它也讓第三列不再對角點敏感:角點稍微一動,第三列的落點就會變成負的。
#: 上一列的牌在一整格(120 像素)之外,模板對不到它。
SEARCH_ABOVE = 8

#: 第三列往上多看幾像素,認牌時用(:func:`search_window` 的 ``row``)。
#:
#: 第三列的牌面頂端其實在格子上面:往上只看 8 像素時,正確高度的模板(92)塞不進去,
#: 只有矮的塞得下。自己第三列曾經因此另外用 66 x 78 的模板,以為是那一排的牌面比較矮,
#: 而矮的模板對不到最上面那一筆:二萬讀成一萬、三萬讀成二萬。
#:
#: 28 場錄影,每張捨牌落地 2 秒後照即時路徑認、對封包(2026-11-15,14152 張):
#:
#: ==================  ======  ============  ============  ==========
#: 第三列              張數    有把握且對    有把握卻錯    讀錯
#: ==================  ======  ============  ============  ==========
#: 自己,66x78、往上 8   637     532           9             33
#: 自己,64x92、往上 24  637     632           0             1
#: 上家,64x92、往上 8   484     447           0             4
#: 上家,64x92、往上 24  484     481           0             0
#: ==================  ======  ============  ============  ==========
#:
#: 下家、對家的第三列與其他兩列不受影響(讀對改錯 0 張)。往上 20 ~ 28 結果相同,16 就開始
#: 變差;高度 90 ~ 94、寬 62 ~ 68 都在同一個高原上,所以不再替自己第三列另外設尺寸。
#: 錄影分成兩半各自看,結論一樣(讀錯 20 → 1、13 → 0)。
SEARCH_ABOVE_LAST = 24

#: 「這一格有沒有牌」看的那一塊,佔一格的比例。與 :data:`FACE` 分開的理由
#: 見那裡。數值就是 :data:`FACE` 改之前的值,有無判斷的所有量測都建立在它上面。
_OCCUPANCY_FACE = (0.72, 0.70)

#: 牌河自己的信心門檻 ``(最低分數, 最小差距)``。
#:
#: 手牌用的是 ``classify`` 裡的 0.55 / 0.04,而牌河**不該共用那一組**,
#: 因為兩邊的風險完全不同:
#:
#: * 手牌認錯了使用者一眼就發現 —— 他正在看自己的手牌。實測靜默錯誤 0.018%。
#: * 牌河沒人會去核對。放銃分析憑它算危險度,算錯了沒有任何症狀。
#:
#: 1921 幀的掃描(見 ``tools/eval_rivers.py`` 的門檻掃描):
#:
#: ====================  ============  ==========
#: 分數 / 差距           靜默錯誤      棄權成本
#: ====================  ============  ==========
#: 0.55 / 0.04(手牌)     0.74%         9.74%
#: 0.55 / 0.08           0.71%         12.97%
#: **0.60 / 0.10**       **0.18%**     **25.38%**
#: 0.65 / 0.12           0.14%         36.49%
#: 0.70 / 0.15           0.14%         50.96%
#: ====================  ============  ==========
#:
#: (這張表是加上 :data:`CHECK_FACE_HEIGHT` 的覆核之後重掃的。覆核之前手牌那組
#: 門檻的靜默錯誤是 3.01%,現行這組是 0.81%。)
#:
#: 取 0.60 / 0.10:靜默錯誤降到四分之一以下,代價是四分之一的牌變成「不確定」。
#: 這個交換划得來,因為**棄權是可以往安全方向處理的** —— 讀不到的牌當成
#: 危險就好,而誤判成安全會放銃。成本不對稱,門檻就該不對稱。
#:
#: ⚠ 只在一份錄影上掃過。換一份素材要重掃一次再決定要不要改。
CONFIDENT = (0.60, 0.10)

#: 橫放的立直宣言牌比直放寬多少(攤平後的像素)。
#:
#: 宣言牌躺著放,量出來佔 110~115px 而直放是 85~88px(一格 90)。多出來的
#: 寬度把**同一列**後面的每一張都往右推這麼多 —— 跨列不會推,因為下一列
#: 從頭開始排。
SIDEWAYS_SHIFT = 27

#: 旋轉模板要贏直放模板多少,才算是候選。
#:
#: 這個數字單獨用是**沒用**的:實測正例最高 +0.122,而正常牌的尾巴衝到
#: +0.270 —— 逐格設門檻一定夾不住。它只負責把候選縮到個位數,真正拍板的是
#: :func:`find_sideways` 最後那一步「挪了之後有沒有變好」。
#:
#: 兩份錄影、4 張宣言牌、313 個候選的量測:
#:
#: ====================  ==========  ==========
#: 候選規則              召回        假陽
#: ====================  ==========  ==========
#: 只看分數差 >= 0       100%        16%
#: 加上「直放沒信心」    100%        6%
#: **再加上挪了變好**    **94.6%**   **0%**
#: ====================  ==========  ==========
_SIDEWAYS_MARGIN = 0.06

#: 比對橫放牌時取的窗寬,以一格為單位。
#:
#: 橫放的牌躺著,寬度超過一格 —— 只取一格會把牌面切掉一截,而被切掉的
#: 那一截正好是旋轉模板要對上的部分。
_SIDEWAYS_WINDOW = 1.4

#: 橫放牌面佔一格的比例 ``(寬, 高)``。對應 :data:`FACE` 的直放版本。
#:
#: **這不是把 :data:`FACE` 的寬高交換。** 第一版就是那樣寫的(0.70 x 0.72),
#: 而掃出來的最佳值是 1.22 x 0.49 —— 寬得多、矮得多。原因是躺下來之後透視
#: 壓縮的軸也跟著換了,所以長寬比不是交換的關係(交換會給 1.29,實際是 2.49)。
#:
#: 代價差很大:四張宣言牌在交換尺寸下的分數是 0.53 附近,**全部過不了
#: :data:`CONFIDENT` 的 0.60**;量出來的尺寸是 0.65~0.81,全部過得了。
#:
#: 掃描結果(兩份錄影、4 張宣言牌,各取三幀;單位是像素,一格 90x120):
#:
#: ================  ==========  ========
#: 牌                最佳尺寸    分數
#: ================  ==========  ========
#: 自己 5m           114x55      0.807
#: 下家 5p           110x59      0.733
#: 對家 5m           106x59      0.794
#: 對家 2m           102x59      0.731(認錯,見下)
#: ================  ==========  ========
#:
#: ⚠ **最佳值跟著座位走** —— 離鏡頭越近越大(自己 114、對家 102)。這裡取的是
#: 中間值 110x59,四家都堪用。要分家給的話得先有更多樣本:現在只有 4 張牌,
#: 分家調就是對單一樣本過擬合。
#:
#: ⚠ 當時對家那張 2m 在任何尺寸下都認成 1m。2026-11-03 在
#: :func:`classify_sideways` 補上數字筆畫覆核,見 :func:`_has_two_man_strokes`;
#: 不是靠換尺寸解決,而且仍只當猜測。
SIDEWAYS_FACE = (1.22, 0.49)

#: 一萬可能對上二萬的一橫,但數字區裡的兩筆不會因此消失。用下半部的「萬」
#: 定位同一張牌,再檢查上半部,不讓共享的紅字決定數字。只覆核一萬,不改整套辨識門檻。
_MAN_NUMBER = 0.48
_MAN_ANCHOR_SCORE = 0.75
_MAN_INK_VALUE = 130
_MAN_INK_SATURATION = 100

#: 判定一格有牌的中位亮度門檻。牌面是象牙色、桌布是深藍,實測真牌 177~223、
#: 桌布 50~62。用中位數而不是平均:取樣區若有一半是牌、一半是桌布,平均會
#: 落在中間變得不好判,中位數則跟著佔多數的那一邊走。
_OCCUPIED_MEDIAN = 110.0

#: 牌背的飽和度下限。這麼飽和的一塊,不會是牌面。
#:
#: 牌背是橘色的,亮度跟牌面一樣高,所以只看亮度分不出來。而河的末端常常會
#: 出現一張牌背 —— 實測上家有 43% 的幀多讀一張,一律在結尾,放大看全是橘色、
#: 沒有任何圖案的牌背。多出來那一張會被硬認成某張牌(分數低、過不了信心門檻),
#: 但**張數已經錯了**,而張數錯會讓那一家整幀被拒絕。所以它傷的不是準確率,
#: 是採用率:上家的採用率因此只有 56.9%。
#:
#: 實測(400 幀、四家):牌面中位飽和度 4(95 百分位 37),牌背中位 126
#: (5 百分位 80)。
_BACK_SATURATION = 70.0

#: 中位數過不了時,亮的像素至少要佔這麼多才算有牌。
#:
#: 九筒、八筒這種畫滿花紋的牌,一半以上的像素是深色的,中位數掉到門檻以下,
#: 那一格就成了河中間的一個洞,整家判成不連續。半莊實測 3163 張牌有 204 張如此,
#: 這個門檻補回 164 張,而 5837 個空格一個都沒有誤判(空格最高 0.37,來自壓到
#: 隔壁的牌)。赤五也靠這個門檻,見 :func:`is_face_up`。
_DENSE_FACE = 0.4

#: 牌背的色相範圍(OpenCV 的 0~179,也就是色環的一半)。**光靠飽和度不夠。**
#:
#: 為什麼要加色相
#: --------------
#: 白板在牌河裡是**淺藍色**的,不是白的 —— 它平躺著,而牌桌的藍光打在一張
#: 完全空白的牌面上就是這個結果。實測(使用者的 2560x1614 畫面,三家各一張):
#:
#: ==============  ======  ========  ======
#: 東西            亮度    飽和度    色相
#: ==============  ======  ========  ======
#: 白板            176     **79**    104
#: 一般牌面        178     1~28      30
#: 牌背            ~140    93~174    5~20
#: 桌布            84      139       112
#: ==============  ======  ========  ======
#:
#: 白板的飽和度 79 已經高過原本的門檻 70,所以它被判成「這格沒有牌」——
#: 牌河中間破一個洞,那一家整幀被丟掉。而牌背的 5 百分位是 80.5,
#: **兩者在飽和度上已經重疊**,再怎麼調那一個數字都分不開。
#:
#: 色相就分得很開:白板 104(藍),牌背 5~20(橘)。所以改成「夠飽和**而且**
#: 是橘的才算牌背」。桌布也是藍的(112),但它暗(84),由 :data:`_OCCUPIED_MEDIAN`
#: 擋掉 —— 三者各由一個維度分開,沒有一個維度要同時做兩件事。
#:
#: 範圍不能只框橘色那一小段。牌背在四家的光照下偏得比想像中多 —— 實測
#: 「結尾多一張」的那一格(上家,35 幀),色相中位 55、5~95 百分位 42~82,
#: 已經是黃綠色了,而不是橘。只框到 40 的話那些牌背全部漏過去,上家的
#: 採用率從 96.7% 掉回 88.5%(連續率仍有 99.3% —— 又是結尾多一張)。
#:
#: 取 90:牌背的 95 百分位是 82,白板是 104,中間還有 22 的空隙。
#:
#: 色環是繞的,所以紅紫兩端都要含進來(接近 0 與接近 179 是同一個顏色)。
_BACK_HUE = (90.0, 170.0)

#: 紙夠多(:data:`_DENSE_FACE`)而墨水有這麼多是紅的,就是赤五或中,不是牌背。
#:
#: 原本用 :data:`~mia.vision.tiles.classify.WHOLE_RED`(0.8),那是在裁過的牌面上量的。
#: 這裡量的是有無判斷用的那一塊,範圍比較大,赤 5 筒只有 0.48~0.72:28 份錄影 14632 張
#: 捨牌裡有 6 張赤 5 筒因此被當成牌背、判成空格,一直到白光掃過把飽和度壓下來才算有牌。
#: 錄影 selfplay-20261110-091423 東1局5本場空了 9 秒,後面兩張一起出現時第幾張對錯了位,
#: 之後自己的五張摸牌全部錯開一手。
#:
#: 牌背與空格這一塊的紅墨幾乎是 0:同一批錄影每張捨牌的下一格裡,看起來像牌背的
#: 678 格,95 百分位是 0。唯一超過 0.45 的是角色立繪的手(指甲是紅的),那一幀的河
#: 本來就不連續、整家丟掉。
_RED_FACE = 0.45

#: :func:`face_patch` 往內裁幾像素。
_FACE_TRIM = 6

#: 整張紅(:data:`~mia.vision.tiles.classify.WHOLE_RED`)的牌只可能是這幾種。
_WHOLE_RED_LABELS = ("0m", "0p", "0s", "7z")


@dataclass(frozen=True, slots=True)
class RiverView:
    """一家牌河的四個角,**相對牌桌矩形**的正規化座標。

    用正規化座標而不是像素,理由與 ROI 相同:同一組數字要能跟著視窗大小走。

    Attributes:
        corners: 四個角 ``((x, y), ...)``,順序是**遠左、遠右、近右、近左**。
            順序就是方向 —— 換順序等於轉 90 度,所以它不只是「四個點」,
            是「四個有編號的點」。
        sideways_scale: 橫放的宣言牌在**這一家**攤平圖上的寬度,相對
            :data:`SIDEWAYS_FACE` / :data:`SIDEWAYS_SHIFT` 的倍數。角點決定攤平後
            的水平比例,而橫放牌的尺寸是照舊角點量的 —— 換了角點就要跟著換。
    """

    corners: tuple[
        tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]
    ]
    sideways_scale: float = 1.0
    #: 認牌的搜尋窗往左多看幾像素。見 :data:`DEFAULT_CORNERS` 的上家。
    left_slack: int = 0
    #: 認牌的搜尋窗往右多看幾像素。見 :data:`DEFAULT_CORNERS` 的下家。
    right_slack: int = 0
    #: 橫放的牌面要認成哪張牌時用的模板尺寸,攤平後的像素。離鏡頭越遠越小,所以每家一組。
    #: 六場 46 張宣言牌:共用 :data:`SIDEWAYS_FACE` 只對 33 張,對家 4/11;分開量 41 張,對家 9/11。
    #: 找哪一格是宣言牌還是用 :data:`SIDEWAYS_FACE`,那邊問的是形狀,而且分數門檻是照它量的。
    sideways_size: tuple[int, int] = (104, 55)

    def quad(self, table: Rect) -> np.ndarray:
        """換算成擷取影像上的像素四邊形。"""
        return np.array(
            [[table.x + x * table.width, table.y + y * table.height] for x, y in self.corners],
            dtype=np.float32,
        )

    def rectify(
        self, image: np.ndarray, table: Rect, *, cell: tuple[int, int] = CELL
    ) -> np.ndarray:
        """把這一家的牌河攤平成 ``6 x 3`` 格的俯視圖。

        Args:
            image: 整張擷取影像(不是 ROI 裁過的)。
            table: 牌桌矩形,見 :class:`~mia.calibration.table.Calibration`。
            cell: 攤平後一格的大小。

        Returns:
            ``(3 * cell高 + 下方延伸, (6 + 3) * cell寬 + 右方延伸)`` 的 BGR 影像,牌面是正的。
            比三列高一截,是給認牌的搜尋窗往下看用的(:data:`SEARCH_BELOW`)。
            右邊多的 3 格給第三排接著長(:data:`OVERFLOW`),再多一截見 :data:`SIDEWAYS_ROOM`。
            格子的位置不變,延伸的部分只是平面的延伸。
        """
        width, height = cell
        target = np.array(
            [[0, 0], [COLUMNS * width, 0], [COLUMNS * width, ROWS * height], [0, ROWS * height]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(self.quad(table), target)
        below = _below(cell)
        room = round(SIDEWAYS_ROOM * width / CELL[0])
        return cv2.warpPerspective(
            image, matrix, ((COLUMNS + OVERFLOW) * width + room, ROWS * height + below)
        )


#: 四家的角點。
#:
#: 量測條件:``data/recordings/20260801-110639`` 幀 12141(2536x1608 擷取、
#: 牌桌矩形 2536x1430),四家牌河 15/17/17/16 張。以座標下降搜出,目標是
#: 「有牌的格數 + 0.9 x 有信心的格數」。
#:
#: 目標函數踩過兩個坑,都留在這裡當紀錄:
#:
#: 1. **只看平均分會讓方框縮小。** 把難認的格子排除在外,平均分就上升了 ——
#:    於是優化器主動漏掉一格,而漏掉的那格讓後面整串索引往前位移一格,
#:    表現出來是「整家幾乎全錯」。所以格數要進目標。
#: 2. **座標下降會卡在偏半格的局部解。** 要挪一整格才會變好,中間那段是變差
#:    的,把步長調小救不了。所以從「原位 + 沿兩個格軸各平移 ±1 格」共九個
#:    起點各跑一次 —— 上家正是靠 ``(-1, 0)`` 那個起點才對上的。
#:
#: 2026-10-30 重搜(對家除外):改用**兩份素材的多幀真值**(各約 60 幀,
#: 加一批河排到第三列的幀),目標是兩份的「有信心且對 − 20 x 有信心卻錯 −
#: 5 x 張數不對」總和。原本的角點是在 110639 一幀上搜的,而 110639 的畫布是
#: 1.7685 不是 16:9,新素材上上家第六欄因此整場 0 次有信心(503 次棄權)。
#: 重搜之後兩份素材都進步,見 ``docs/cv_mjai.md`` §3.6。
#:
#: **對家晚了一天(2026-10-31)。** 重搜的角點改變了攤平後的水平比例,橫放的
#: 宣言牌對不上照舊比例量的旋轉模板 —— 對家立直一度從 296 次命中變成 0 次。
#: 所以先讓宣言牌的尺寸跟著角點走(:attr:`RiverView.sideways_scale`),再搜:
#: 對家用 0.9(0.85 ~ 0.95 結果完全相同,取中間)。兩份素材全部幀對封包真值:
#:
#: ==========  ===============  ===========  ========================
#: 素材        有信心且對       有信心卻錯   三列
#: ==========  ===============  ===========  ========================
#: 110639      11111 → 12104    25 → 14      80.8/65.1/78.9 → 83.3/70.7/79.2
#: 123746      4293 → 4711      18 → 8       80.0/63.9 → 89.0/68.0
#: ==========  ===============  ===========  ========================
#:
#: 立直宣言牌 297 命中 / 14 漏 / 0 誤報(舊角點 296 / 15 / 0)。
#:
#: ⚠ **只在一種長寬比上驗過。** 角點是相對牌桌矩形的比例,理論上跟著縮放;
#: 但雀魂在不同長寬比下排版不同(``20260801-112437`` 是 1.83,整份讀不出來)。
DEFAULT_CORNERS: dict[str, RiverView] = {
    "own": RiverView(((0.3978, 0.4839), (0.5907, 0.4859), (0.5998, 0.7021), (0.3887, 0.6975))),
    # 下家第一排前兩張比格線偏右幾像素,5 索右邊那排被切掉就像 2 索,赤 5 索也一樣(五場各一次)。
    # 十五份錄影 1795 張下家捨牌,落地 2.5 秒後認最新那一格:往右放寬 6 像素,有信心且對
    # 1774 → 1783,有信心卻錯 5 → 1,錯的總數 12 → 5;放寬 12 結果相同。
    "shimocha": RiverView(
        ((0.5883, 0.4964), (0.5777, 0.2678), (0.7125, 0.2657), (0.7346, 0.4922)),
        right_slack=6,
    ),
    # 對家同樣量 1856 張:往左放寬 8 像素,有信心且對 1824 → 1837,讀錯 12 → 9,有信心卻錯維持 0。
    # 往右放寬沒有作用。
    "toimen": RiverView(
        ((0.5866, 0.2720), (0.4088, 0.2699), (0.4174, 0.1350), (0.5747, 0.1422)),
        sideways_scale=0.9,
        left_slack=8,
        sideways_size=(96, 63),
    ),
    # 上家最後一欄的牌比格線偏左,模板滑不到正確的位置。實打兩場逐欄量:這一欄只有 26/33,其他
    # 位置 94~100%。往左放寬 8 像素變成 31/33,有信心的 24 → 31,有信心的錯 0,其他欄不變。
    # 十五份錄影再量一次(1787 張)仍是最好的;再往右放寬 6 像素沒有幫助。
    "kamicha": RiverView(
        ((0.4160, 0.2667), (0.4077, 0.4920), (0.2488, 0.5002), (0.2847, 0.2667)),
        left_slack=8,
        sideways_size=(100, 55),
    ),
}


def face_size(cell: tuple[int, int] = CELL, *, seat: str | None = None) -> tuple[int, int]:
    """模板該縮到多大。傳給 :func:`~mia.vision.tiles.classify.classify` 的 ``size``。

    Args:
        cell: 一格多大。
        seat: 哪一家。對家攤平之後牌面比較高,見 :data:`_TALLER`。
    """
    height = round(FACE[1] * cell[1]) * _TALLER.get(seat or "", 1.0)
    return round(FACE[0] * cell[0]), round(height)


def _below(cell: tuple[int, int]) -> int:
    return round(SEARCH_BELOW * cell[1] / CELL[1])


def search_window(
    flat: np.ndarray,
    rect: Rect,
    cell: tuple[int, int] = CELL,
    *,
    left: int = 0,
    right: int = 0,
    row: int | None = None,
) -> np.ndarray:
    """認一格牌要看的那一塊:格子本身,往下延伸 :data:`SEARCH_BELOW`、
    往上延伸 :data:`SEARCH_ABOVE`(到影像頂端為止)。

    **認牌一律從這裡取,不要自己切 ``flat[rect.as_slice()]``。** 切格子本身的話
    第一列的牌面底部在窗外,模板滑不到正確的位置 —— 那正是二萬讀成一萬的原因。

    ``row`` 是這一格在第幾列(從 0 算)。給了而且是最後一列時,往上改看
    :data:`SEARCH_ABOVE_LAST`。不給就照舊,橫放牌的搜尋與評測工具量的時候都是照舊的範圍。
    """
    above = SEARCH_ABOVE_LAST if row is not None and row >= ROWS - 1 else SEARCH_ABOVE
    top = max(rect.y - round(above * cell[1] / CELL[1]), 0)
    start = max(rect.x - left, 0)
    return flat[top : rect.y + rect.height + _below(cell), start : rect.x + rect.width + right]


#: 覆核用的第二個模板高度,以一格的高度為單位。即 96 像素。
#:
#: 2026-10-29 改成 0.803:主模板從 0.70 改成 0.77(見 :data:`FACE`),覆核維持
#: 原本 0.73 / 0.70 的**比例**(92 → 96)。維持比例而不是取整數 0.80,是因為
#: 覆核高度由 :func:`classify_river_tile` 依呼叫端給的 ``size`` 按比例推 ——
#: 校正的探針(``ui/panel/tablerect.py``)刻意用舊的 84 高,比例不變它才會
#: 跟以前一模一樣(84 → 88)。實測覆核 96 與單一尺度在兩份素材上結果
#: 相同 —— 主模板的高度對了之後,第二個尺度不再擋下任何東西。留著是因為
#: 它不花正確率,而它當初擋的那一類錯(尺度給錯人)換一份素材可能又出現。
#:
#: 以下是改之前的紀錄。
#:
#: 為什麼要第二個尺度
#: ------------------
#: :data:`FACE` 是掃出來的最佳值,但它是**整體**最佳,不是每一張都最佳。
#: 實測 ``2m`` 在 0.70 時有三分之二被讀成 ``1m``,而且錯的那個分數還更高
#: (0.692 vs 0.670)—— 門檻調不動它,因為它不是「分數不夠」,是「分數給錯人」。
#:
#: 原因是牌面在格子裡的位置比假設的更低,模板的最佳落點常常頂在格子下緣
#: (實測四家有 12~57% 的最佳位置剛好貼在搜尋範圍的底邊)。模板拉高到 0.73
#: 時 ``2m`` 的正確率跳到 55~65%,但**其他牌開始變差**(整體 94.7% → 92.7%),
#: 所以沒有一個高度兩邊都好。
#:
#: 那就不要選邊 —— **兩個高度都算一次,答案不一樣就棄權**。尺度是這裡的
#: 干擾參數,而「換個尺度答案就變了」本身就是不可信的證據。
#:
#: 481 幀的量測(第二個高度掃 0.72 / 0.73 / 0.75):
#:
#: ====================  ==========  ==========  ==========
#: 策略                  每張牌      靜默錯誤    棄權
#: ====================  ==========  ==========  ==========
#: 單一尺度 0.70          94.7%       0.65%       24.47%
#: **一致 0.70 + 0.73**  **94.7%**   **0.19%**   **25.40%**
#: 一致 0.70 + 0.75      94.7%       0.19%       27.18%
#: 取高分 0.70 / 0.75    95.5%       0.50%       18.62%
#: ====================  ==========  ==========  ==========
#:
#: 取「一致 0.73」:靜默錯誤降到不到三分之一,只多花 0.93 個百分點的棄權。
#: 「取高分」那一列每張牌最漂亮、棄權也最低,但**靜默錯誤只降一半** ——
#: 牌河沒人會去核對,那一欄才是該看的。見 :data:`CONFIDENT` 的同一個理由。
CHECK_FACE_HEIGHT = 0.77 * 0.73 / 0.70


def classify_river_tile(
    cell: np.ndarray,
    templates: TemplateSet,
    *,
    size: tuple[int, int] | None = None,
    labels: Collection[str] | None = None,
) -> Match:
    """認一格牌河的牌,並用第二個模板尺度覆核。

    Args:
        cell: 攤平後**一整格**的影像(不要自己先裁成牌面 ——
            對齊是 :func:`cv2.matchTemplate` 的工作)。
        templates: 牌面模板集。
        size: 主要的模板尺寸,預設 :func:`face_size`。
        labels: 只比這幾種牌。``None`` 是全部。

    Returns:
        與 :func:`~mia.vision.tiles.classify.classify` 同樣的 ``Match``。
        兩個尺度答案不一致時,回傳的 ``Match`` 把另一個答案當成**同分的次高**
        —— 差距因此是 0,過不了任何信心門檻。

        這樣寫而不是多回一個布林值,是為了讓診斷輸出直接說得出原因:
        ``1m 0.70(次 2m 0.70)⚠`` 一眼就看得出是兩個候選打平,
        不是分數不夠。
    """
    width, height = size if size is not None else face_size()
    # merge_red:牌河裡赤五與普通五完全等價(振聽、筋都看普通五),所以
    # 「次高是自己的紅版本」不構成歧義。見 classify 的 merge_red 說明。
    best = classify(cell, templates, size=(width, height), merge_red=True, labels=labels)
    # 用比例換算而不是直接乘 CELL —— 呼叫端給的 size 可能來自別的格子大小,
    # 那時候硬套 CELL 會讓兩個尺度的相對關係跑掉。
    check_height = round(height * CHECK_FACE_HEIGHT / FACE[1])
    if check_height == height:
        return best
    other = classify(cell, templates, size=(width, check_height), merge_red=True, labels=labels)
    if other.label == best.label:
        return best
    return Match(
        label=best.label,
        score=best.score,
        runner_up=other.label,
        runner_up_score=best.score,
        brightness=best.brightness,
    )


def settle_river_five(
    window: np.ndarray, match: Match, templates: TemplateSet, *, size: tuple[int, int]
) -> str:
    """只在模板真正對到的牌面上分赤五,避免固定格子混入桌布與黑色牌邊。

    上家第一張赤五萬實測固定框紅墨只有 0.58,對齊後 0.86。重比贏家這一種
    牌就能取到位置,不必再認全部牌種,也不必放寬紅色門檻。
    """
    if match.label[0] not in "05" or match.label[-1] not in "mps":
        return match.label
    face = _aligned_face(window, match.label, templates, size)
    if face is None:
        return match.label
    return settle_five(match.label, face)


def _aligned_face(
    window: np.ndarray, label: str, templates: TemplateSet, size: tuple[int, int]
) -> np.ndarray | None:
    """``label`` 那張模板在 ``window`` 裡對到的牌面,四邊各裁 :data:`_FACE_TRIM`。

    固定格子會混入桌布與黑色牌邊,量顏色要量在真的牌面上。模板比窗大就回 ``None``。
    """
    best = -2.0
    face = None
    width, height = size
    for name, template in templates.scaled(size):
        too_big = template.shape[0] > window.shape[0] or template.shape[1] > window.shape[1]
        if name != label or too_big:
            continue
        _, score, _, at = cv2.minMaxLoc(
            cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
        )
        if score > best:
            best = score
            face = window[at[1] : at[1] + height, at[0] : at[0] + width]
    if face is None:
        return None
    return face[_FACE_TRIM:-_FACE_TRIM, _FACE_TRIM:-_FACE_TRIM]


@dataclass(frozen=True, slots=True)
class River:
    """一家牌河讀出來的結果。

    Attributes:
        cells: 每一格在**攤平後影像**上的矩形,由遠而近、由左而右。長度固定
            :data:`SLOTS` —— 空格也留著,因為「第幾格」要對得上捨牌順序。
        occupied: 每一格有沒有牌。
        sideways: 哪一格是橫放的立直宣言牌,沒有就是 ``None``。格子的位置
            已經把它算進去了 —— 這個欄位留著是為了讓上層說得出
            「這一家立直了」,那是 ``Reach`` 事件的來源。
        clipped: **知道有牌但讀不到**的格子。一列裡有橫放牌的時候,那一列的
            物理寬度超過六格,於是最後一格落在攤平用的四邊形外面。這種格子
            的 ``occupied`` 仍然是 ``True``(張數與連續性都要對),但
            ``cells`` 裡的矩形是切掉的 —— 上層**必須棄權**,不要拿它去認牌。
    """

    cells: tuple[Rect, ...]
    occupied: tuple[bool, ...]
    sideways: int | None = None
    clipped: tuple[int, ...] = ()

    @property
    def count(self) -> int:
        """看得見幾張牌。"""
        return sum(self.occupied)

    @property
    def filled(self) -> tuple[int, ...]:
        """有牌的那幾格的索引。"""
        return tuple(i for i, on in enumerate(self.occupied) if on)

    def is_plausible(self) -> bool:
        """有牌的格子是不是從頭連續排到某一格。

        牌河是**從第 0 格依序往後填**的,中間不會有洞 —— 被別家鳴走的牌後面
        會往前遞補。所以出現「有、沒有、有」就代表攤平歪了或是抓在動畫中間,
        整家丟掉比較安全。

        與手牌的張數檢查是同一個用意,而那個檢查實測攔下了八成的靜默錯誤。
        """
        return self.filled == tuple(range(self.count))


def read_river(
    flat: np.ndarray,
    *,
    cell: tuple[int, int] = CELL,
    sideways: int | None = None,
    scale: float = 1.0,
) -> River:
    """在**攤平後**的影像上切 :data:`SLOTS` 格,並判斷每一格有沒有牌。

    第三排後面接的那幾格(:data:`OVERFLOW`)要前一格有牌才算。那一帶已經不是牌河,
    離得遠的東西(上家那邊是自家的頭像)不能湊成一張牌,讓 :meth:`River.is_plausible`
    整家丟掉。

    Args:
        flat: :meth:`RiverView.rectify` 的輸出。
        cell: 攤平時用的一格大小。
        sideways: 哪一格是橫放的立直宣言牌(:func:`find_sideways` 的輸出)。
            給了的話,**同一列**後面的格子整排往右挪 :data:`SIDEWAYS_SHIFT`。
            不確定的時候給 ``None`` —— 挪錯比不挪糟,因為不挪只錯那一張,
            挪錯會讓那一列後面全錯。
        scale: 這一家的 :attr:`RiverView.sideways_scale`。

    Returns:
        每一格的位置與有無。**不判斷牌面是什麼** —— 那是
        :func:`~mia.vision.tiles.classify.classify` 的工作。
    """
    if flat.ndim != 3 or flat.shape[2] != 3:
        raise ValueError(f"需要 BGR 三通道影像,拿到 shape={flat.shape}")

    width, height = cell
    cells: list[Rect] = []
    occupied: list[bool] = []
    clipped: list[int] = []
    for index in range(SLOTS):
        column, row = slot(index)
        shift = _shift_of(index, sideways, scale)
        rect = Rect(column * width + shift, row * height, width, height)
        cells.append(rect)
        if column >= COLUMNS and (not occupied[-1] or (column + 1) * width > flat.shape[1]):
            occupied.append(False)
            continue
        if rect.x + rect.width <= _row_columns(row) * width:
            occupied.append(_occupied(flat, _face_of(rect, cell)))
            continue
        # 挪出去了。**有無要用沒挪的位置判,不能判成空的。**
        #
        # 判成空的會讓那一列破一個洞,而洞會讓 :meth:`River.is_plausible`
        # 把整家這一幀丟掉 —— 實測舊素材 10 次、新素材 5 次,全是立直之後。
        # 那等於用「扔掉整家」換「宣言牌之後的正確率變好看」,而被扔掉的
        # 其他五張本來是讀得到的。
        here = Rect(column * width, row * height, width, height)
        there = _occupied(flat, _face_of(here, cell))
        occupied.append(there)
        if there and rect.x + rect.width > flat.shape[1]:
            clipped.append(index)
    return River(
        cells=tuple(cells),
        occupied=tuple(occupied),
        sideways=sideways,
        clipped=tuple(clipped),
    )


def _shift_of(index: int, sideways: int | None, scale: float = 1.0) -> int:
    """這一格要不要讓開橫放牌多出來的寬度。

    只有**同一列、在它後面**的格子要讓。下一列從頭排,不受影響 —— 這是
    實測的:宣言牌把後面推了 27px,而推的範圍在換列的地方就斷了。
    """
    if sideways is None or index <= sideways:
        return 0
    return sideways_shift(scale) if slot(index)[1] == slot(sideways)[1] else 0


def sideways_shift(scale: float = 1.0) -> int:
    """橫放牌把同一列後面推開多少像素。見 :data:`SIDEWAYS_SHIFT`。"""
    return round(SIDEWAYS_SHIFT * scale)


def find_sideways(
    flat: np.ndarray,
    templates: TemplateSet,
    *,
    river: River | None = None,
    cell: tuple[int, int] = CELL,
    candidates: Sequence[int] | None = None,
    scale: float = 1.0,
) -> int | None:
    """哪一格是橫放的立直宣言牌 —— 沒有就回 ``None``。

    為什麼需要它
    ------------
    宣言牌橫放,佔的寬度多 27px,而格線是固定等寬的 —— 所以它**本身**認不出
    來,而且同一列後面的每一張都偏。實測(兩份錄影):宣言牌那一格的正確率是
    **0.0%**、有信心的張數是 **0**;宣言牌之後那幾張從 96% 掉到 33%。

    怎麼判
    ------
    三道關卡,每一道都是因為前一道單獨不夠才加上去的:

    1. **直放認不出來。** 宣言牌 221/221 格都過不了 :data:`CONFIDENT` ——
       它真的沒有直放,所以直放模板本來就認不出它。而正常格子有六成多是
       認得出來的,這一刀砍掉大半。靈敏度 100%,零代價。
    2. **旋轉模板贏得比較多**(:data:`_SIDEWAYS_MARGIN`)。只縮候選,
       不拍板 —— 單獨用的話假陽 6%。
    3. **挪了之後認得出來的牌變多。** 這一關才是拍板的。前兩關的假陽裡
       51/92 是**九筒** —— 九筒是 3x3 的圓點,轉九十度跟原來幾乎一樣,
       所以「像不像轉過的」對它原則上無解。那就別問了,直接問我們真正在意
       的事:假設它橫放、把後面挪開,那幾張有沒有變得認得出來。
       真的橫放牌後面本來全偏著,挪完會對回來;九筒誤判後面本來是對的,
       挪完會壞掉。實測 0/92 假陽通過這一關。

    宣言牌是當列最後一張的時候沒有東西可以驗,於是回 ``None``。這裡原本說那時候它只錯
    自己一張,不礙事。但那一張是立直者的現物,實打一場讀錯的牌有 9 張是宣言牌。所以即時
    那條路不靠這裡:點數一變就知道宣言牌是哪一張,見 ``TableWorker._mark_declared``。
    這個偵測器留給點數沒讀到的時候。

    Args:
        flat: 攤平後的影像。
        templates: 牌面模板集(直放的;旋轉版由 :meth:`TemplateSet.rotated` 來)。
        river: 已經讀好的牌河,省一次重讀。**必須是沒挪過的**那一份。
        cell: 攤平時用的一格大小。
        candidates: 只檢查這幾格,``None`` 代表全部有牌的格子。

            即時那條路用得到:每一格都問一次要約 460 毫秒(四家 1830),
            而呼叫端通常已經知道哪幾格可疑 —— 宣言牌一定是**認不出來的**
            那幾格之一(實測 221/221 都過不了 :data:`CONFIDENT`),而且
            一定**不是當列最後一張**(最後一張沒有後續可驗,見第三關)。
            把候選縮到那幾格,大部分的幀會直接回 ``None`` 而不花錢。
        scale: 這一家的 :attr:`RiverView.sideways_scale`。

    Returns:
        橫放那一格的索引,或 ``None``。拿它餵
        :func:`read_river` 的 ``sideways``,並記得那一列最後一格可能因此
        落在四邊形外面(見 :attr:`River.clipped`)。
    """
    if river is None:
        river = read_river(flat, cell=cell)
    size = face_size(cell)
    rotated_size = sideways_face_size(cell, scale)

    best: tuple[float, int] | None = None
    wanted = (
        river.filled if candidates is None else tuple(k for k in candidates if k in river.filled)
    )
    for index in wanted:
        upright = classify_river_tile(
            search_window(flat, river.cells[index], cell), templates, size=size
        )
        if upright.score >= CONFIDENT[0] and upright.margin >= CONFIDENT[1]:
            continue
        patch = _sideways_patch(flat, index, cell)
        upright_score = _top_score(patch, templates, size)
        rotated_score = _top_score(patch, templates.rotated(), rotated_size)
        if upright_score is None or rotated_score is None:
            continue
        lead = rotated_score - upright_score
        if lead >= _SIDEWAYS_MARGIN and (best is None or lead > best[0]):
            best = (lead, index)

    if best is None:
        return None
    return best[1] if _shift_helps(flat, river, best[1], templates, cell, scale) else None


#: 認宣言牌是哪一張時,搜尋窗往格子左邊多看幾像素(以 :data:`CELL` 的寬度為準)。
#:
#: 橫放的牌左緣比格線偏左,窗從格線開始的話旋轉模板滑不到正確的位置。28 場錄影、沒有被鳴走的
#: 宣言牌 211 張,打出來 2.5 秒後照即時路徑認、對封包(2026-11-15):
#:
#: ==========  ======================  ==================================
#: 家          從格線開始              往左 12
#: ==========  ======================  ==================================
#: 自己        49/49(104 x 55)        49/49(不變)
#: 下家        56/61(104 x 55)        58/61(不變)
#: 對家        41/51(88 x 63)         46/51(96 x 63)
#: 上家        45/50(92 x 55)         50/50(100 x 55)
#: 合計        191/211                 203/211
#: ==========  ======================  ==================================
#:
#: 對家、上家的尺寸跟著重掃:窗放寬之後,寬 92 ~ 104(對家)、92 ~ 108(上家)都在同一個高原上,
#: 取中間。往左 24 與 12 結果相同。錄影分兩半各自看都變好;對家 7 張錯改對、2 張對改錯。
#: 剩下讀錯的多半是立繪或角色的手還蓋在牌上。打出來 1.5 秒後是 153 → 165(那時立繪常常還在)。
#:
#: 只給 :func:`classify_sideways` 用。:func:`find_sideways` 找哪一格是橫放時照舊從格線開始,
#: 沒有重量過。
SIDEWAYS_LEFT = 12


def _sideways_patch(
    flat: np.ndarray, index: int, cell: tuple[int, int], *, left: int = 0
) -> np.ndarray:
    """比對橫放牌的那一塊:往右寬到 :data:`_SIDEWAYS_WINDOW` 格,上下與
    :func:`search_window` 一樣延伸。``left`` 是往左多看幾像素。

    理由與 :data:`SEARCH_ABOVE` 相同:第三列的宣言牌一樣會被切頂。兩份素材
    對封包真值逐幀比過,換成這個窗之後立直偵測的命中、漏判、誤判**完全不變**。
    """
    width, height = cell
    column, row = slot(index)
    x = column * width
    rect = Rect(x, row * height, min(round(width * _SIDEWAYS_WINDOW), flat.shape[1] - x), height)
    return search_window(flat, rect, cell, left=left)


def sideways_face_size(cell: tuple[int, int] = CELL, scale: float = 1.0) -> tuple[int, int]:
    """橫放牌面在攤平圖上的像素大小。見 :data:`SIDEWAYS_FACE`。

    ``scale`` 只縮寬度:角點換了改變的是攤平後的水平比例。
    """
    return (round(cell[0] * SIDEWAYS_FACE[0] * scale), round(cell[1] * SIDEWAYS_FACE[1]))


def classify_sideways(
    flat: np.ndarray,
    index: int,
    templates: TemplateSet,
    *,
    cell: tuple[int, int] = CELL,
    scale: float = 1.0,
    size: tuple[int, int] | None = None,
) -> Match:
    """認橫放的立直宣言牌是哪一張。

    用的是逆時針轉過的模板(:meth:`TemplateSet.rotated`)與一個比一格更寬的
    窗 —— 躺著的牌比一格寬,只取一格會把牌面切掉一截,而被切掉的正好是
    要對上的部分。

    整牌讀成一萬時,另外看「萬」字上方是否清楚有兩橫,避免一萬對上二萬的
    其中一橫。這只修正猜測,不提升信心,見 :func:`_has_two_man_strokes`。

    為什麼要單獨一支:直放的 :func:`classify_river_tile` 對這一格的正確率是
    **0.0%**、有信心的張數是 **0**(兩份錄影、28 格)。那不是門檻的問題 ——
    它真的沒有直放,用直放模板問錯了問題。

    Args:
        flat: 攤平後的影像。
        index: 橫放那一格的索引(:func:`find_sideways` 的輸出)。
        templates: **直放的**模板集,旋轉在裡面做。
        cell: 攤平時用的一格大小。
        scale: 這一家的 :attr:`RiverView.sideways_scale`。
        size: 這一家的 :attr:`RiverView.sideways_size`。``None`` 用共用的尺寸。

    Returns:
        與 :func:`classify_river_tile` 同樣的 ``Match``,但**永遠不會有信心**
        —— 差距被歸零。見下。

    Note:
        **為什麼刻意讓它過不了門檻。**

        :data:`SIDEWAYS_FACE` 量對之後,分數從 0.53 升到 0.65~0.81,於是它開始
        **有信心地講錯話**:舊素材那張 2m 被認成 1m,22 格裡 10 格有信心、
        靜默錯誤 100%。正確率從 0.0% 升到 54.5%,但換來的是有信心的錯誤 ——
        那個交換在放銃分析裡是賠的(讀不到的牌當危險處理,成本遠低於把
        危險牌說成別的牌)。

        而且證據量差了三個數量級:直放那條路的門檻是在 1921 幀上掃出來的,
        橫放這條路**總共只有 4 張不同的宣言牌**,其中一張在任何尺寸下都認錯。
        四張牌不足以讓一個讀數有資格宣稱把握。

        寫法沿用 :func:`classify_river_tile` 兩個尺度不一致時的做法:把次高分
        設成與最高分相同,差距因此是 0。標籤與分數照樣留著 —— 診斷輸出看得到
        「它以為是什麼」,而上層拿不到「可以採信」。
    """
    patch = _sideways_patch(flat, index, cell, left=round(SIDEWAYS_LEFT * cell[0] / CELL[0]))
    face = size or sideways_face_size(cell, scale)
    rotated = templates.rotated()
    best = classify(patch, rotated, size=face)
    if best.label == "1m" and _has_two_man_strokes(patch, templates, face):
        # 重新取二萬本身的分數。筆畫覆核只改猜測,下方仍然把信心差距歸零。
        two = classify(patch, rotated, size=face, labels=("2m",))
        best = Match("2m", two.score, "1m", best.score, two.brightness)
    aligned = _aligned_face(patch, best.label, rotated, face)
    if aligned is not None and red_ink(aligned) >= WHOLE_RED:
        # 整張紅的只可能是赤五或中,與直放的一樣(TableWorker._recheck_reds)。赤五的數字也是
        # 紅的,轉過的模板比起來淡,實測對家列首的赤五萬被切掉半張,剩下的比成一萬;只拿這四種
        # 比就是赤五萬。28 場別家 160 張宣言牌:151 → 152 張對,沒有變錯的。
        best = classify(patch, rotated, size=face, labels=_WHOLE_RED_LABELS)
    # 赤不赤看顏色,與直放的一樣(settle_river_five)。原本沒有這一步,宣言牌是赤五時照圖案
    # 選,而赤五與普通五圖案一樣:使用者實打下家宣言打赤五萬,事件流寫成普通五萬。
    return Match(
        label=settle_river_five(patch, best, rotated, size=face),
        score=best.score,
        runner_up=best.runner_up,
        runner_up_score=best.score,
        brightness=best.brightness,
    )


def _has_two_man_strokes(
    patch: np.ndarray, templates: TemplateSet, size: tuple[int, int]
) -> bool:
    """讀成一萬時,同一張牌的數字區是否清楚有二萬的兩橫。

    整張牌比對會讓一萬對上二萬的下橫,紅色的「萬」又一樣,於是錯的分數反而
    更高。先靠「萬」定位,只數上方黑色、分離且橫長的筆畫。看不到完整數字、
    定位不清楚、筆畫黏在一起時都不改答案,不憑模板分數強行換牌。
    """
    upright = cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE)
    width, height = size[::-1]
    split = round(height * _MAN_NUMBER)
    anchor: tuple[float, tuple[int, int]] | None = None
    for label, face in templates.scaled((width, height)):
        if label != "1m":
            continue
        _, score, _, at = cv2.minMaxLoc(
            cv2.matchTemplate(upright, face[split:], cv2.TM_CCOEFF_NORMED)
        )
        if anchor is None or score > anchor[0]:
            anchor = (score, (int(at[0]), int(at[1])))
    if anchor is None or anchor[0] < _MAN_ANCHOR_SCORE:
        return False
    x, y = anchor[1]
    y -= split
    if y < 0:
        return False
    numeral = upright[y : y + split, x : x + width]
    hsv = cv2.cvtColor(numeral, cv2.COLOR_BGR2HSV)
    ink = ((hsv[:, :, 2] < _MAN_INK_VALUE) & (hsv[:, :, 1] < _MAN_INK_SATURATION))
    count, _, stats, centres = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    strokes = []
    for index in range(1, count):
        left, top, wide, tall, area = stats[index]
        if wide < width * 0.2 or wide < tall * 1.25 or area < width * split * 0.008:
            continue
        # 數字被截斷時,三萬也可能只剩兩橫。碰到窗邊就沒有覆核的資格。
        if top == 0 or top + tall >= split or left == 0 or left + wide >= width:
            return False
        strokes.append((float(centres[index][1]), int(wide)))
    if len(strokes) != 2:
        return False
    (upper_y, upper_width), (lower_y, lower_width) = sorted(strokes)
    return (
        lower_y - upper_y >= split * 0.15
        and lower_width >= width * 0.5
        and 0.35 <= upper_width / lower_width <= 0.85
    )


def _top_score(patch: np.ndarray, templates: TemplateSet, size: tuple[int, int]) -> float | None:
    """整套模板裡最高的那個相關係數。模板比窗還大就回 ``None``。"""
    top: float | None = None
    for _, face in templates.scaled(size):
        if face.shape[0] >= patch.shape[0] or face.shape[1] >= patch.shape[1]:
            return None
        _, score, _, _ = cv2.minMaxLoc(cv2.matchTemplate(patch, face, cv2.TM_CCOEFF_NORMED))
        top = score if top is None else max(top, score)
    return top


def _confident_count(
    flat: np.ndarray,
    columns: Sequence[int],
    row: int,
    shift: int,
    templates: TemplateSet,
    cell: tuple[int, int],
) -> int:
    """這幾格裡有幾格認得出來(整排往右挪 ``shift``)。"""
    width, height = cell
    size = face_size(cell)
    found = 0
    for column in columns:
        x = column * width + shift
        if x < 0 or x + width > flat.shape[1]:
            continue
        match = classify_river_tile(
            search_window(flat, Rect(x, row * height, width, height), cell), templates, size=size
        )
        if match.score >= CONFIDENT[0] and match.margin >= CONFIDENT[1]:
            found += 1
    return found


def _shift_helps(
    flat: np.ndarray,
    river: River,
    index: int,
    templates: TemplateSet,
    cell: tuple[int, int],
    scale: float = 1.0,
) -> bool:
    """把同一列後面的格子挪開之後,認得出來的牌有變多嗎。

    見 :func:`find_sideways` 第三關。沒有後續可驗的時候回 ``False`` ——
    寧可漏掉,因為那種情況下漏掉不會錯任何一張牌。
    """
    column, row = slot(index)
    after = [c for c in range(column + 1, _row_columns(row)) if river.occupied[row * COLUMNS + c]]
    if not after:
        return False
    plain = _confident_count(flat, after, row, 0, templates, cell)
    moved = _confident_count(flat, after, row, sideways_shift(scale), templates, cell)
    return moved > plain


def _face_of(cell: Rect, size: tuple[int, int]) -> Rect:
    """格子正中央、牌面該在的那一塊。

    **有無判斷只能看這裡,不能看整格。** 一格比一張牌大一圈(:data:`_OCCUPANCY_FACE`
    是 0.72 x 0.70,也就是牌面只佔一格的一半),所以一格裡裝著一張牌時,
    另外一半是桌布 —— 整格取中位數會落在牌與桌布之間。

    實測:一局開頭河裡只有一張牌時,那一格整格的中位亮度是 97,而門檻是
    110 —— 判成空的。症狀是「每局開頭的幀全部被拒絕」,而 own 的採用率
    因此只有一半。
    """
    face_width = round(_OCCUPANCY_FACE[0] * size[0])
    face_height = round(_OCCUPANCY_FACE[1] * size[1])
    return Rect(
        cell.x + (cell.width - face_width) // 2,
        cell.y + (cell.height - face_height) // 2,
        face_width,
        face_height,
    )


def face_patch(flat: np.ndarray, cell: Rect) -> np.ndarray:
    """一格裡的牌面,外圍再裁掉一點:看顏色時不要算到桌布與牌的側面。

    裁 6 像素是掃出來的:赤五與普通五的紅墨比例在這裡分得最開,裁 12 像素時
    索子的差距從 0.26 縮到 0.20。
    """
    face = _face_of(cell, CELL)
    return flat[
        face.y + _FACE_TRIM : face.y + face.height - _FACE_TRIM,
        face.x + _FACE_TRIM : face.x + face.width - _FACE_TRIM,
    ]


def _occupied(image: np.ndarray, cell: Rect) -> bool:
    """這一塊是一張**攤開的捨牌**嗎。

    兩道都要過:

    * 夠亮 —— 不是桌布。見 :data:`_OCCUPIED_MEDIAN`。
    * 不是橘的 —— 不是牌背。見 :data:`_BACK_SATURATION` 與 :data:`_BACK_HUE`。

    只看亮度的話牌背會過關,因為橘色跟象牙色一樣亮;而只看飽和度的話**白板**
    會被擋掉,因為它平躺著會染上桌子的藍。三樣東西要三個維度才分得開。

    另外擋掉叫牌提示的光框,見 :func:`_call_glow`。
    """
    patch = image[cell.as_slice()]
    if patch.size == 0:
        return False
    grey = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    return _face_up(patch, grey, hsv) and not _call_glow(patch, grey=grey, hsv=hsv)


#: 叫牌提示的光框:淡綠色(OpenCV 色相 45 ~ 90、飽和度 25 以上)、夠亮(灰階 140 以上)。
_GLOW_HUE = (45, 90)
_GLOW_SATURATION = 25
_GLOW_BRIGHT = 140
#: 亮的像素裡至少這麼多是光框的顏色,而且亮的部分不到一格的這麼多,才是光框。
_GLOW_SHARE = 0.6
_GLOW_AREA = 0.5


def _call_glow(
    patch: np.ndarray, *, grey: np.ndarray | None = None, hsv: np.ndarray | None = None
) -> bool:
    """這一格亮,是因為隔壁那張牌的叫牌提示光框,不是有牌。

    自己能鳴的那張牌會被框上一圈淡綠色的光,光溢到下一格,下一格就被判成有牌(亮度中位 112,
    門檻 110)。牌河多出一張讀不出來的牌,接著那張被鳴走,河又短回去。真人一場東三局:這張假牌
    佔掉了對家下一張真的捨牌的位置,9 索因此從事件流裡消失。真人鳴牌前會猶豫,光框亮得久,
    比電腦場常見。

    光框那一格的亮像素八成是淡綠色,但亮的只佔兩成多;牌面的亮像素是象牙色,真人一場九萬多格
    99.9% 在 0.32 以下。牌面整張發亮(和了、立直的白光)時淡綠能到 0.54,但那時亮的佔滿整格。
    """
    if patch.size == 0:
        return False
    if grey is None:
        grey = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    bright = grey > _GLOW_BRIGHT
    area = float(bright.mean())
    if area == 0 or area >= _GLOW_AREA:
        return False
    if hsv is None:
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hue, saturation = hsv[:, :, 0], hsv[:, :, 1]
    glow = bright & (hue >= _GLOW_HUE[0]) & (hue <= _GLOW_HUE[1]) & (saturation >= _GLOW_SATURATION)
    return float(glow.sum()) / float(bright.sum()) >= _GLOW_SHARE


#: 牌的側面:橘色(OpenCV 的 HSV)。比 :data:`_BACK_HUE` 窄,牌面上的紅字不算。
_SIDE = ((8, 100, 100), (28, 255, 255))

#: 一欄裡至少這麼多是橘色,才算側面的直條;連續至少這麼多欄。
_SIDE_COLUMN = 0.7
_SIDE_WIDTH = 4

#: 直條右邊的牌面佔比低於這個,才算「後面沒有牌」。
_SIDE_PAPER = 0.5


def side_spill(flat: np.ndarray, cell: Rect) -> bool:
    """這一格亮,是因為前一格那張牌被抬起來、側面溢進來,不是有牌。

    兩種時候牌會被抬起來,露出右邊橘色的側面,連同外圍的光壓到下一格:

    * 自己可以吃碰的那張牌,等自己決定的那段時間(外圍一圈淡綠色的光框)。吃只能吃上家的,
      所以幾乎都發生在上家。
    * 滑鼠停在手牌上時,河裡同一種牌會放大、染成淡藍。

    下一格因此被判成有牌,認出來是分數 0.4 ~ 0.6 的雜訊(綠色的直邊最像二索),停了一輪就被當成
    一張讀不出來的捨牌收下。之後那一家真的打牌時序號已經被佔掉:實測 selfplay-20261102-053001
    東三局一本場,上家的七筒從事件流裡消失,換成填進去的二索。:func:`_call_glow` 只認得
    「亮的像素大半是淡綠色」的格子,被抬起來的牌連白色的側面一起溢進來時認不出來。

    溢進來的那一格有一條從上到下的橘色直條,直條右邊是桌布(或光框),沒有牌面;真的牌的
    牌面那一塊沒有橘色的直條(側面在牌面以外)。十場錄影(2026-11-15):對局中別家「封包沒有
    對應、3 秒內又消失」的 68 格擋掉 53 格(剩下的是角色的手與立繪),收下當下的 6093 張真牌
    誤擋 1 張(分數 0.42、猜二索,本身就像溢出),停穩的 14152 張真牌 0 張。

    只給「要不要收下新的一格」用,不改 :func:`read_river` 的有無判斷:滑鼠停著的時候河中間的
    牌也會被抬起來,壓到的是後面真的牌,那一格不能變成洞。
    """
    patch = flat[_face_of(cell, CELL).as_slice()]
    if patch.shape[0] < 2 or patch.shape[1] <= _SIDE_WIDTH:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    side = cv2.inRange(hsv, *_SIDE) > 0
    columns = side.mean(axis=0) >= _SIDE_COLUMN
    width = start = 0
    run: int | None = None
    for index, on in enumerate([*columns, False]):
        if on and run is None:
            run = index
        elif not on and run is not None:
            if index - run > width:
                width, start = index - run, run
            run = None
    if width < _SIDE_WIDTH:
        return False
    after = start + width
    if after >= patch.shape[1] - 3:
        return False
    hue, saturation = hsv[:, after:, 0], hsv[:, after:, 1]
    glow = (hue >= _GLOW_HUE[0]) & (hue <= _GLOW_HUE[1]) & (saturation >= _GLOW_SATURATION)
    grey = cv2.cvtColor(patch[:, after:], cv2.COLOR_BGR2GRAY)
    paper = (grey > _OCCUPIED_MEDIAN) & ~glow & ~side[:, after:]
    return float(paper.mean()) < _SIDE_PAPER


#: 鳴牌特效字的顏色:青色(碰,OpenCV 色相 91~98)與薄荷綠(吃,76~83),飽和度 50~100。
_BANNER_HUE = (60, 100)
_BANNER_SATURATION = 40
#: 亮的像素至少佔一格的這麼多,而其中至少這麼多是特效的顏色。
_BANNER_BRIGHT = 0.3
_BANNER_SHARE = 0.7


def call_banner(flat: np.ndarray, cell: Rect) -> bool:
    """這一格被別家鳴牌的特效字(碰、吃)蓋住了。

    對家一鳴牌,特效字有半秒多蓋在上家河的前兩格。被蓋住的格子夠亮、又不是橘的,判成有牌,
    停穩兩輪就被當成上家的新捨牌收下(讀成 3p、S 之類)。上家那一手的序號因此被佔掉,真的牌
    出現時事件流裡已經是假的那張。29 場錄影上家捨牌錯 17 張,有 8 張是這樣,全是第 1、2 張。

    特效那一格的亮像素幾乎全是青綠色(0.88~1.0);真的牌面是象牙色,28 份錄影 14632 張捨牌
    停穩後最高 0.49(索子的綠),白板 689 張最高 0.005。吃的特效蓋到第 2 格的那一段是奶油色,
    這一格本身看不出來,所以上層要看整條河有沒有一格是特效,而不是只看要收的那一格。

    跟 :func:`side_spill` 一樣只給「要不要收下新的一格」用,不改 :func:`read_river` 的有無判斷。
    """
    patch = flat[_face_of(cell, CELL).as_slice()]
    if patch.size == 0:
        return False
    grey = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    bright = grey > _OCCUPIED_MEDIAN
    count = int(bright.sum())
    if count < _BANNER_BRIGHT * bright.size:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hue, saturation = hsv[:, :, 0], hsv[:, :, 1]
    tint = (
        bright
        & (hue >= _BANNER_HUE[0])
        & (hue <= _BANNER_HUE[1])
        & (saturation >= _BANNER_SATURATION)
    )
    return float(tint.sum()) / count >= _BANNER_SHARE


def is_face_up(patch: np.ndarray) -> bool:
    """這一塊是一張**翻開的牌**嗎 —— 不是桌布,也不是牌背。

    三樣東西要三個維度才分得開:只看亮度的話牌背會過關(橘色跟象牙色一樣亮),
    只看飽和度的話**白板**會被擋掉(它平躺著會染上桌子的藍)。

    牌河與寶牌面板共用這一支。兩邊問的是同一個問題 —— 寶牌槽裡不是翻開的
    指示牌就是橘色的牌背,而那正是這裡擋掉的東西。門檻是在牌河上量的
    (見 :data:`_OCCUPIED_MEDIAN`、:data:`_BACK_SATURATION`、:data:`_BACK_HUE`),
    寶牌面板實測翻開的槽飽和度 37、牌背 169 —— 分得比牌河還開。
    """
    if patch.size == 0:
        return False
    # 亮度用灰階而不是 HSV 的 V。V 是三通道的最大值,所以藍色桌布的 V
    # 會被藍通道拉高到門檻以上 —— 那會讓空格子變成「有牌」。
    grey = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    return _face_up(patch, grey, hsv)


def _face_up(patch: np.ndarray, grey: np.ndarray, hsv: np.ndarray) -> bool:
    """同一格的亮度、色相與紙面佔比共用轉好的通道,判斷條件完全相同。"""
    face, _ = _tile_masks(grey, hsv)
    dense = float(face.mean()) >= _DENSE_FACE
    if median_u8(grey) < _OCCUPIED_MEDIAN and not dense:
        return False
    # 赤五整張紅,中位數落在牌背的色相上:實測赤 5 筒因此被當成牌背,河中間一個洞,
    # 整家判成不連續。兩個條件要一起看:牌背也紅,但沒有紙。只看紙的話,動畫中的牌
    # 與半張牌背會過關。門檻見 :data:`_RED_FACE`。
    if dense and red_ink(patch, hsv=hsv) >= _RED_FACE:
        return True
    return not _is_back(median_u8(hsv, 0), median_u8(hsv, 1))


def face_coverage(patch: np.ndarray) -> float:
    """這一塊裡「是攤開的牌面」的像素佔多少,0~1。

    :func:`_occupied` 的逐像素版本,問的是同一件事,只是不先取中位數就表態。
    有無判斷要的是一個是非題,而**對齊**要的是程度:格線壓到隔壁的牌時,
    那一格仍然「有牌」,但牌面只佔得到一半。中位數看不出這件事,佔比看得出。

    門檻故意與 :func:`_occupied` 共用。兩邊各寫一份的話,哪天調了其中一個,
    另一個會安靜地跟著不準 —— 而那種不準不會有任何錯誤訊息。
    """
    if patch.size == 0:
        return 0.0
    face, _ = tile_masks(patch)
    return float(face.mean())


def tile_masks(patch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """逐像素的「是牌面」與「是牌背」,兩張布林圖。

    :func:`face_coverage` 與副露的佔用長度(:mod:`mia.vision.tiles.melds`)
    共用。副露要**兩樣都算**:暗槓兩端是背面,只看牌面的話暗槓中間一定有洞。
    門檻與 :func:`is_face_up` 同一組,理由見那幾個常數。
    """
    grey = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    return _tile_masks(grey, hsv)


def _tile_masks(grey: np.ndarray, hsv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hue, saturation = hsv[:, :, 0], hsv[:, :, 1]
    back = ((hue <= _BACK_HUE[0]) | (hue >= _BACK_HUE[1])) & (saturation >= _BACK_SATURATION)
    return (grey > _OCCUPIED_MEDIAN) & ~back, back


def _is_back(hue: float, saturation: float) -> bool:
    """這一塊是橘色的牌背嗎。

    飽和度低的時候色相是雜訊(一塊近乎無彩的象牙色,色相是哪個值都不奇怪),
    所以**兩個條件要一起看**:夠飽和,而且落在橘色那一段。
    """
    if saturation < _BACK_SATURATION:
        return False
    return hue <= _BACK_HUE[0] or hue >= _BACK_HUE[1]
