import itertools

import pytest
from pydantic import ValidationError

from scribe.doc.blocks import (
    BLOCK_ID_PATTERN,
    MAX_BLOCK_MD,
    MAX_DOCUMENT_CHARS,
    Block,
    BlockDocument,
    export_markdown,
    generate_block_id,
    normalize_text,
    parse_markdown,
    parse_text,
    reconcile,
)


def _md_list(blocks: list[Block]) -> list[str]:
    return [block.md for block in blocks]


def test_block_schema_and_document_serialization() -> None:
    block = Block(
        id="b7k2m2qa",
        type="heading",
        level=2,
        md="## Решения",
    )
    paragraph = Block(id="b3x2p2zt", type="paragraph", md="Текст")
    document = BlockDocument(schema=1, blocks=[block, paragraph])
    dumped = document.model_dump()
    assert dumped["schema"] == 1
    assert dumped["blocks"][0] == {
        "id": "b7k2m2qa",
        "type": "heading",
        "level": 2,
        "md": "## Решения",
    }
    assert dumped["blocks"][1]["id"] == "b3x2p2zt"
    restored = BlockDocument.model_validate(dumped)
    assert restored == document


def test_block_id_generator_pattern_and_uniqueness() -> None:
    used: set[str] = set()
    for _ in range(500):
        block_id = generate_block_id(used)
        assert BLOCK_ID_PATTERN.fullmatch(block_id)
        assert block_id not in used
        used.add(block_id)


def test_block_schema_rejects_bad_id_and_unknown_type() -> None:
    with pytest.raises(ValidationError):
        Block(id="bad", type="paragraph", md="x")
    with pytest.raises(ValidationError):
        Block(id="baaaaaaa", type="unknown", md="x")  # type: ignore[arg-type]


def test_empty_and_whitespace_parse_to_zero_blocks() -> None:
    assert parse_markdown("") == []
    assert parse_markdown("   \n\t\n  ") == []
    assert parse_text("") == []
    assert parse_text(" \n\n\t\n") == []


def test_crlf_and_bom_normalize_to_same_blocks_as_lf() -> None:
    lf = "# Heading\n\nFirst paragraph\n\n- one\n- two\n"
    crlf_bom = "\ufeff# Heading\r\n\r\nFirst paragraph\r\n\r\n- one\r\n- two\r\n"
    cr_only = "# Heading\r\rFirst paragraph\r\r- one\r- two\r"
    lf_blocks = parse_markdown(lf)
    crlf_blocks = parse_markdown(crlf_bom)
    cr_blocks = parse_markdown(cr_only)
    assert _md_list(crlf_blocks) == _md_list(lf_blocks)
    assert [b.type for b in crlf_blocks] == [b.type for b in lf_blocks]
    assert _md_list(cr_blocks) == _md_list(lf_blocks)
    assert normalize_text("\ufeffa\r\nb\rc") == "a\nb\nc"


def test_nul_and_disallowed_controls_rejected() -> None:
    for bad in ["a\x00b", "a\x01b", "a\x0bb", "a\x7fb", "a\x85b"]:
        with pytest.raises(ValueError):
            parse_markdown(bad)
        with pytest.raises(ValueError):
            parse_text(bad)
    assert normalize_text("a\tb\nc") == "a\tb\nc"


def test_surrogates_rejected_and_astral_unicode_accepted() -> None:
    surrogate = chr(0xD800)
    for bad in ["a" + surrogate + "b", surrogate, chr(0xDFFF)]:
        with pytest.raises(ValueError, match="surrogate"):
            normalize_text(bad)
        with pytest.raises(ValueError, match="surrogate"):
            parse_markdown(bad)
        with pytest.raises(ValueError, match="surrogate"):
            parse_text(bad)
    with pytest.raises(ValueError, match="surrogate"):
        reconcile([], "bad " + surrogate)

    valid_md = "# Заголовок 😀\n\nAstral 🧪 and emoji 🚀\n"
    blocks = parse_markdown(valid_md)
    assert [block.type for block in blocks] == ["heading", "paragraph"]
    assert "😀" in blocks[0].md
    assert "🧪" in blocks[1].md and "🚀" in blocks[1].md
    text_blocks = parse_text("Emoji 😀\n\nAstral 🧪")
    assert _md_list(text_blocks) == ["Emoji 😀", "Astral 🧪"]
    assert normalize_text("😀 🧪") == "😀 🧪"


def test_link_reference_definition_is_raw_and_survives_export() -> None:
    source = "[ref]: http://x\n"
    blocks = parse_markdown(source)
    assert len(blocks) == 1
    assert blocks[0].type == "raw"
    assert blocks[0].md == "[ref]: http://x"
    exported = export_markdown(blocks)
    assert "[ref]: http://x" in exported
    reparsed = parse_markdown(exported)
    assert len(reparsed) == 1
    assert reparsed[0].type == "raw"
    assert reparsed[0].md == blocks[0].md


def test_link_reference_before_paragraph_preserves_both() -> None:
    source = "[ref]: http://x\n\nSee [link][ref].\n"
    blocks = parse_markdown(source)
    assert [(b.type, b.md) for b in blocks] == [
        ("raw", "[ref]: http://x"),
        ("paragraph", "See [link][ref]."),
    ]
    assert [b.md for b in parse_markdown(export_markdown(blocks))] == _md_list(blocks)


def test_yaml_front_matter_fixture_loses_no_content() -> None:
    source = (
        "---\n"
        "title: Scribe\n"
        "tags: [a, b]\n"
        "---\n"
        "\n"
        "# Heading\n"
        "\n"
        "Body text.\n"
    )
    blocks = parse_markdown(source)
    assert len(blocks) >= 2
    combined = "\n".join(_md_list(blocks))
    for line in ["---", "title: Scribe", "tags: [a, b]", "# Heading", "Body text."]:
        assert line in combined
    exported = export_markdown(blocks)
    assert "title: Scribe" in exported
    assert "tags: [a, b]" in exported
    assert "Body text." in exported
    reparsed = parse_markdown(exported)
    assert _md_list(reparsed) == _md_list(blocks)


def test_gfm_table_is_one_table_block() -> None:
    source = "| a | b |\n|---|---|\n| 1 | 2 |\n"
    blocks = parse_markdown(source)
    assert len(blocks) == 1
    assert blocks[0].type == "table"
    assert blocks[0].md == source.rstrip("\n")


def test_strikethrough_enabled_inside_paragraph() -> None:
    blocks = parse_markdown("~~old~~ new\n")
    assert len(blocks) == 1
    assert blocks[0].type == "paragraph"
    assert blocks[0].md == "~~old~~ new"


def test_loose_list_is_one_list_block() -> None:
    source = "- a\n\n- b\n\n- c\n"
    blocks = parse_markdown(source)
    assert len(blocks) == 1
    assert blocks[0].type == "list"
    assert "a" in blocks[0].md and "c" in blocks[0].md
    assert blocks[0].md == "- a\n\n- b\n\n- c"


def test_trailing_blank_lines_are_not_part_of_block_md() -> None:
    eof_list = parse_markdown("- a\n\n- b\n\n")
    assert len(eof_list) == 1
    assert eof_list[0].md == "- a\n\n- b"

    extra_blanks = parse_markdown("- a\n\n- b\n\n\n\n")
    assert len(extra_blanks) == 1
    assert extra_blanks[0].md == "- a\n\n- b"

    mid_document = parse_markdown("- a\n\n- b\n\n\n\nnext paragraph\n")
    assert [(b.type, b.md) for b in mid_document] == [
        ("list", "- a\n\n- b"),
        ("paragraph", "next paragraph"),
    ]
    assert mid_document[0].md.count("\n\n") == 1


def test_trailing_nonblank_whitespace_is_preserved() -> None:
    blocks = parse_markdown("text with trailing spaces   \n\n\n")
    assert len(blocks) == 1
    assert blocks[0].md == "text with trailing spaces   "


def test_reconcile_noop_round_trip_with_trailing_list_blanks() -> None:
    sources = [
        "- a\n\n- b\n\n",
        "- a\n\n- b\n\n\n\n",
        "text\n\n- a\n\n- b\n\n\n",
        "text\n\n- a\n\n- b\n\n\n\nafter\n\n\n",
    ]
    for source in sources:
        blocks = parse_markdown(source)
        exported = export_markdown(blocks)
        reconciled, derived = reconcile(blocks, exported)
        assert derived == []
        assert [(b.id, b.md, b.type, b.level) for b in reconciled] == [
            (b.id, b.md, b.type, b.level) for b in blocks
        ]


def test_export_parse_idempotence_property_varied_documents() -> None:
    fragments = [
        "Paragraph line\nwith continuation",
        "# Heading\n\n## Subheading",
        "- tight one\n- tight two",
        "- loose one\n\n- loose two",
        "```python\n# x\n\nprint(1)\n```",
        "| a | b |\n|---|---|\n| 1 | 2 |",
        "> quoted line\n>\n> second",
        "[ref]: http://example.com",
    ]
    documents: list[str] = []
    for fragment in fragments:
        for trailing in ["", "\n", "\n\n", "\n\n\n\n"]:
            documents.append(fragment + trailing)
    for left, right in itertools.product(fragments, repeat=2):
        for separator in ["\n\n", "\n\n\n"]:
            for trailing in ["\n", "\n\n\n\n"]:
                documents.append(left + separator + right + trailing)

    for source in documents:
        blocks = parse_markdown(source)
        export1 = export_markdown(blocks)
        reparsed = parse_markdown(export1)
        export2 = export_markdown(reparsed)
        assert export2 == export1
        assert export_markdown(parse_markdown(export2)) == export1
        assert [(b.md, b.type, b.level) for b in reparsed] == [
            (b.md, b.type, b.level) for b in blocks
        ]
        assert export_markdown(blocks) == export1


def test_fenced_code_with_hash_remains_code() -> None:
    source = "```python\n# x\nprint(1)\n```\n"
    blocks = parse_markdown(source)
    assert len(blocks) == 1
    assert blocks[0].type == "code"
    assert blocks[0].level is None
    assert "# x" in blocks[0].md
    assert blocks[0].md.startswith("```python")


def test_block_types_for_core_markdown_constructs() -> None:
    source = (
        "## Heading\n\n"
        "Paragraph\n\n"
        "> Quote\n\n"
        "---\n\n"
        "<div>html</div>\n\n"
        "1. one\n2. two\n"
    )
    blocks = parse_markdown(source)
    assert [b.type for b in blocks] == [
        "heading",
        "paragraph",
        "quote",
        "rule",
        "html",
        "list",
    ]
    assert blocks[0].level == 2


def test_parse_text_splits_blank_line_separated_paragraphs() -> None:
    source = "first line\ncontinues\n\nsecond paragraph\n\n\n third \n"
    blocks = parse_text(source)
    assert [b.type for b in blocks] == ["paragraph", "paragraph", "paragraph"]
    assert _md_list(blocks) == [
        "first line\ncontinues",
        "second paragraph",
        " third ",
    ]


def test_parse_text_does_not_escape_markdown() -> None:
    blocks = parse_text("**bold** text\n\nsecond\n")
    assert len(blocks) == 2
    assert blocks[0].md == "**bold** text"


def test_export_parse_export_idempotent_mixed_fixture() -> None:
    source = (
        "---\n"
        "title: Fixture\n"
        "---\n"
        "\n"
        "# Heading\n"
        "\n"
        "Paragraph with ~~strike~~.\n"
        "\n"
        "| a | b |\n"
        "|---|---|\n"
        "| 1 | 2 |\n"
        "\n"
        "- loose\n"
        "\n"
        "- list\n"
        "\n"
        "```\n"
        "# code\n"
        "```\n"
        "\n"
        "[ref]: http://example.com\n"
    )
    first = parse_markdown(source)
    export1 = export_markdown(first)
    second = parse_markdown(export1)
    export2 = export_markdown(second)
    assert _md_list(second) == _md_list(first)
    assert export2 == export1
    assert [b.type for b in second] == [b.type for b in first]


def test_empty_export_is_idempotent() -> None:
    exported = export_markdown([])
    assert parse_markdown(exported) == []
    assert export_markdown(parse_markdown(exported)) == exported


def test_document_and_block_limits() -> None:
    with pytest.raises(ValueError, match="document_too_large"):
        parse_markdown("x" * (MAX_DOCUMENT_CHARS + 1))
    with pytest.raises(ValueError, match="block_too_large"):
        parse_markdown("x" * (MAX_BLOCK_MD + 1))
    assert len(parse_markdown("x" * MAX_BLOCK_MD)) == 1


def test_parse_markdown_generates_unique_valid_ids() -> None:
    blocks = parse_markdown("# A\n\nB\n\nC\n")
    ids = [b.id for b in blocks]
    assert len(ids) == len(set(ids)) == 3
    assert all(BLOCK_ID_PATTERN.fullmatch(block_id) for block_id in ids)


def test_reconcile_middle_edit_preserves_other_ids_and_derives_replace() -> None:
    old = parse_markdown("one\n\ntwo\n\nthree\n")
    new_blocks, derived = reconcile(old, "one\n\nTWO CHANGED\n\nthree\n")
    assert [b.md for b in new_blocks] == ["one", "TWO CHANGED", "three"]
    assert new_blocks[0].id == old[0].id
    assert new_blocks[1].id == old[1].id
    assert new_blocks[2].id == old[2].id
    assert len(derived) == 1
    assert derived[0].op == "replace"
    assert derived[0].id == old[1].id
    assert derived[0].md == "TWO CHANGED"


def test_reconcile_insert_between_preserves_neighbors_and_allocates_one_id() -> None:
    old = parse_markdown("one\n\ntwo\n")
    new_blocks, derived = reconcile(old, "one\n\ninserted\n\ntwo\n")
    assert [b.md for b in new_blocks] == ["one", "inserted", "two"]
    assert new_blocks[0].id == old[0].id
    assert new_blocks[2].id == old[1].id
    new_id = new_blocks[1].id
    assert BLOCK_ID_PATTERN.fullmatch(new_id)
    assert new_id not in {b.id for b in old}
    assert len(derived) == 1
    assert derived[0].op == "insert_before"
    assert derived[0].before_id == old[1].id


def test_reconcile_delete_and_unchanged() -> None:
    old = parse_markdown("one\n\ntwo\n\nthree\n")
    unchanged, derived_unchanged = reconcile(old, export_markdown(old))
    assert [b.id for b in unchanged] == [b.id for b in old]
    assert derived_unchanged == []

    deleted, derived_deleted = reconcile(old, "one\n\nthree\n")
    assert [b.md for b in deleted] == ["one", "three"]
    assert [b.id for b in deleted] == [old[0].id, old[2].id]
    assert [op.op for op in derived_deleted] == ["delete"]
    assert derived_deleted[0].id == old[1].id


def test_reconcile_replace_multi_pairs_by_position_and_new_extra() -> None:
    old = parse_markdown("one\n\ntwo\n")
    new_blocks, _ = reconcile(old, "ONE\n\nTWO\n\nTHREE\n")
    assert [b.md for b in new_blocks] == ["ONE", "TWO", "THREE"]
    assert new_blocks[0].id == old[0].id
    assert new_blocks[1].id == old[1].id
    assert new_blocks[2].id not in {b.id for b in old}


def test_reconcile_is_deterministic_for_ids_and_structure() -> None:
    old = parse_markdown("alpha\n\nbeta\n\ngamma\n")
    markdown = "alpha\n\nnew middle\n\ngamma\n"
    first_blocks, first_ops = reconcile(old, markdown)
    second_blocks, second_ops = reconcile(old, markdown)
    assert [(b.id, b.md, b.type) for b in first_blocks] == [
        (b.id, b.md, b.type) for b in second_blocks
    ]
    assert [op.model_dump() for op in first_ops] == [
        op.model_dump() for op in second_ops
    ]


def test_reconcile_empty_to_content_and_content_to_empty() -> None:
    blocks, ops = reconcile([], "# A\n\nB\n")
    assert [b.md for b in blocks] == ["# A", "B"]
    assert [op.op for op in ops] == ["append", "append"]
    remaining, delete_ops = reconcile(blocks, "")
    assert remaining == []
    assert [op.op for op in delete_ops] == ["delete", "delete"]
