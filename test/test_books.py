import unittest

from client.book import PAPER, BookView, text_width
from server.books import BOOKS, document_from_markdown, paginate, parse_inline, parse_markdown
from server.items import ITEMS, _item_from_entry
from server.recipes import craft_match


class BookTests(unittest.TestCase):
    def test_markdown_pages_and_styles(self):
        title, blocks = document_from_markdown(
            "# Field Notes\n\nRice likes **water** and *room*.\n\n- One\n- Two\n\n---\n\n## Next\n\n`seeds`\n"
        )
        self.assertEqual(title, "Field Notes")
        self.assertFalse(any(block.kind == "heading" and block.text == "Field Notes" for block in blocks))
        pages = paginate(blocks, width=40, height=8)
        self.assertGreaterEqual(len(pages), 2)
        self.assertTrue(any("Rice likes " in line.text for line in pages[0].lines))
        styles = {style for text, style in parse_inline("Rice likes **water** and *room*.") if text.strip()}
        self.assertIn("bold", styles)
        self.assertIn("italic", styles)
        self.assertTrue(any(block.kind == "list" and len(block.items) == 2 for block in blocks))
        self.assertTrue(any("seeds" in line.text for page in pages for line in page.lines))

    def test_page_break_starts_a_fresh_page(self):
        blocks = parse_markdown("Short.\n\n---\n\nAfter.\n")
        pages = paginate(blocks, width=40, height=12)
        self.assertEqual(len(pages), 2)
        self.assertIn("Short.", pages[0].lines[0].text)
        self.assertIn("After.", pages[1].lines[0].text)

    def test_journal_documents_the_new_crops(self):
        book = BOOKS["farmers_journal"]
        self.assertEqual(book.title, "Farmer's Journal")
        text = " ".join(line.text for page in book.pages(48, 18) for line in page.lines)
        for phrase in (
            "eight blocks",
            "three blocks tall",
            "right-click",
            "cocoa leaves",
            "green dye",
            "berry jam",
            "jungle",
            "three dashes",
        ):
            self.assertIn(phrase, text)

    def test_journal_item_opens_the_book(self):
        item = ITEMS["farmers_journal"]
        self.assertEqual(item.book, "farmers_journal")
        self.assertEqual(item.right, "use")
        self.assertIsNone(craft_match(("cow_leather",)))

    def test_guidebooks_cover_workshops_tools_and_mobs(self):
        expected = {
            "settlers_notes": ("Settler's Notes", ("pit kiln", "two bricks", "fire stick")),
            "furnace_handbook": ("Furnace Handbook", ("kilning", "blast furnace", "wheat flour")),
            "workshop_tables": ("Workshop Tables", ("sixteen sticks", "stonecutter", "stonework")),
            "catalyst_notes": ("Catalyst Notes", ("side by side", "two catalyst slots", "same table")),
            "miners_manual": ("Miner's Manual", ("knapped flint", "mining level", "bronze")),
            "field_bestiary": ("Field Bestiary", ("raw beef", "rotten flesh", "lichenete")),
        }
        leftovers = {
            "furnace_handbook": ("brick", "", "", ""),
            "workshop_tables": ("stone_bricks", "", "", ""),
            "catalyst_notes": ("flint", "", "", ""),
            "miners_manual": ("knapped_flint", "", "", ""),
            "field_bestiary": ("bone", "", "", ""),
        }
        for book_id, (title, phrases) in expected.items():
            book = BOOKS[book_id]
            self.assertEqual(book.title, title)
            text = " ".join(line.text for page in book.pages(48, 18) for line in page.lines).lower()
            for phrase in phrases:
                self.assertIn(phrase, text, book_id)
            item = ITEMS[book_id]
            self.assertEqual(item.book, book_id)
            self.assertEqual(item.right, "use")
            self.assertEqual(item.tabs, ("books",))
            if book_id in leftovers:
                made = craft_match(leftovers[book_id])
                self.assertTrue(made is None or made[0] != book_id, book_id)
        fire = craft_match(("plant_fiber", "", "stick", ""))
        self.assertEqual(fire[:2], ("fire_stick", 4))
        self.assertIsNone(craft_match(("plant_fiber", "stick", "", "")))

    def test_unknown_book_is_rejected(self):
        with self.assertRaises(ValueError):
            _item_from_entry(
                {
                    "id": "missing_journal",
                    "model": "flat",
                    "texture": "book",
                    "right": "use",
                    "book": "not_a_book",
                },
                "Missing Journal",
                {"tools"},
            )

    def test_reader_turns_a_spread_at_a_time(self):
        view = BookView()
        view.open("farmers_journal")
        frame = view.layout(1280, 720)
        actions = [hit.action for hit in frame.hits]
        self.assertIn("book:next", actions)
        self.assertIn("book:close", actions)
        self.assertGreater(view._page_count, 2)
        view.turn(1)
        self.assertEqual(view.page, 2)
        view.page = 10_000
        view.turn(1)
        self.assertLess(view.page, view._page_count)
        self.assertEqual(view.page % 2, 0)

    def test_page_text_stays_on_its_own_page(self):
        view = BookView()
        view.open("farmers_journal")
        view.layout(1280, 720)
        for _ in range(view._page_count):
            frame = view.layout(1280, 720)
            papers = [rect for rect in frame.rects if rect[4] == PAPER]
            rows = {}
            for spec in frame.labels:
                if spec.anchor_x != "left" or not spec.text:
                    continue
                width = text_width(spec.text, spec.size, spec.bold, spec.italic)
                home = None
                for paper in papers:
                    if paper[0] <= spec.x <= paper[0] + paper[2]:
                        home = paper
                        break
                self.assertIsNotNone(home, spec.text)
                self.assertLessEqual(spec.x + width, home[0] + home[2] + 1.0, spec.text)
                rows.setdefault(round(spec.y, 1), []).append((spec.x, spec.x + width, spec.text))
            for row in rows.values():
                row.sort()
                for (start, end, text), (nxt, _stop, other) in zip(row, row[1:]):
                    self.assertLessEqual(end, nxt + 1.0, f"{text!r} overlaps {other!r}")
            view.turn(1)


if __name__ == "__main__":
    unittest.main()