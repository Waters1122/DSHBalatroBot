"""官方 Balatro 简体中文名称表的完整性、映射与查询测试。"""

from __future__ import annotations

import balatro_zh_names as zh_names


def test_official_zh_tables_have_complete_counts_and_samples() -> None:
    assert len(zh_names.JOKER_ZH_NAMES) == 150
    assert len(zh_names.CONSUMABLE_ZH_NAMES) == 52
    assert len(zh_names.VOUCHER_ZH_NAMES) == 34
    assert len(zh_names.PACK_ZH_NAMES) == 15
    assert len(zh_names.BLIND_ZH_NAMES) == 30
    assert len(zh_names.TAG_ZH_NAMES) == 24
    assert len(zh_names.KEY_TO_ZH_NAME) == 305

    for table in (
        zh_names.JOKER_ZH_NAMES,
        zh_names.CONSUMABLE_ZH_NAMES,
        zh_names.VOUCHER_ZH_NAMES,
        zh_names.PACK_ZH_NAMES,
        zh_names.BLIND_ZH_NAMES,
        zh_names.TAG_ZH_NAMES,
    ):
        assert all(key and value for key, value in table.items())

    expected = {
        "j_hanging_chad": "未断选票",
        "j_mime": "哑剧演员",
        "j_drivers_license": "驾驶执照",
        "j_riff_raff": "乌合之众",
        "j_turtle_bean": "黑龟豆",
        "j_card_sharp": "老千小丑",
        "j_dna": "DNA",
        "j_blackboard": "黑板",
        "j_photograph": "照片",
        "c_cryptid": "神秘生物",
        "c_temperance": "节制",
        "c_pluto": "冥王星",
        "v_magic_trick": "魔术",
        "p_arcana_normal": "秘术包",
        "bl_final_vessel": "靛紫之杯",
        "bl_needle": "针",
        "bl_ox": "公牛",
        "bl_small": "小盲注",
        "tag_buffoon": "小丑标签",
    }
    for key, value in expected.items():
        assert zh_names.KEY_TO_ZH_NAME[key] == value
        assert zh_names.lookup_zh_name(key) == value


def test_en_card_name_to_zh_exclusions_and_official_mapping() -> None:
    mapping = zh_names.EN_CARD_NAME_TO_ZH
    assert len(mapping) == 228
    for banned in (
        "Joker",
        "DNA",
        "Small Blind",
        "Big Blind",
        "Boss",
        "Tag",
        "Buff",
        "Debuff",
        "Reroll",
        "Steel",
        "Glass",
        "J",
        "Q",
        "K",
        "A",
    ):
        assert banned not in mapping

    expected = {
        "Hanging Chad": "未断选票",
        "Driver's License": "驾驶执照",
        "Mime": "哑剧演员",
        "Riff-Raff": "乌合之众",
        "Turtle Bean": "黑龟豆",
        "Photograph": "照片",
        "Blackboard": "黑板",
        "Blueprint": "蓝图",
        "Brainstorm": "头脑风暴",
        "Vampire": "吸血鬼",
        "Cryptid": "神秘生物",
        "Violet Vessel": "靛紫之杯",
        "The Needle": "针",
    }
    for en_name, zh_name in expected.items():
        assert mapping[en_name] == zh_name
    assert all(zh_name in zh_names.KEY_TO_ZH_NAME.values() for zh_name in mapping.values())


def test_lookup_zh_name_handles_fallback_pack_suffix_and_unknown() -> None:
    assert zh_names.lookup_zh_name(None, "Hanging Chad") == "未断选票"
    assert zh_names.lookup_zh_name(None, "hanging  chad") == "未断选票"
    assert zh_names.lookup_zh_name(None, "Small Blind") == "小盲注"
    assert zh_names.lookup_zh_name(None, "DNA") == "DNA"
    assert zh_names.lookup_zh_name(None, "Voucher Tag") == "优惠券标签"
    assert zh_names.lookup_zh_name("p_arcana_normal_4") == "秘术包"
    assert zh_names.lookup_zh_name("J_HANGING_CHAD") == "未断选票"
    assert zh_names.lookup_zh_name(None, None) is None
    assert zh_names.lookup_zh_name("unknown", "Unknown English Name") is None
    assert zh_names.lookup_zh_name("j_unknown", "Hanging Chad") == "未断选票"
