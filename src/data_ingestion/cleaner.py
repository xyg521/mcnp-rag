"""
Deep cleaning pipeline for MCNP5 parsed documents.
Raw parsed text → cleaned plain text → structured Markdown files (per chapter).
"""
import json
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from loguru import logger

from src.utils.config import settings

# ── Unicode subscript mapping ──────────────────────────────────────────────
# Common subscripts appearing in MCNP formulas (e.g. xₘₐₓ → x_max)
SUBSCRIPT_MAP: Dict[str, str] = {
    'ᵁ': '_r',   # ᵑ  modifier letter small r  (used as subscript r)
    'ᵄ': '_m',   # ᵄ  modifier letter small m  (used as subscript m)
    'ᵊ': '_n',   # ᵊ  modifier letter small n
    'ᵣ': '_r',   # ᵣ  modifier letter small r
    'ᵧ': '_y',   # ᵧ  modifier letter small y
    'ₐ': '_a',   # ₐ
    'ₑ': '_e',   # ₑ
    'ₒ': '_o',   # ₒ
    'ₓ': '_x',   # ₓ
    'ₕ': '_h',   # ₕ
    'ₖ': '_k',   # ₖ
    'ₗ': '_l',   # ₗ
    'ₘ': '_m',   # ₘ
    'ₙ': '_n',   # ₙ
    'ₚ': '_p',   # ₚ
    'ₛ': '_s',   # ₛ
    'ₜ': '_t',   # ₜ
}
# Full-width / special characters
MISC_CHAR_MAP: Dict[str, str] = {
    '−': '-',    # −  minus sign
    '–': '-',    # –  en dash
    '—': '--',   # —  em dash
    '×': 'x',    # ×  multiplication sign
    '°': 'deg',  # °  degree sign
}


@dataclass
class ChapterSection:
    """A single chapter/section with its content."""
    level: int          # heading level (2=chapter, 3=section, 4=subsection)
    heading: str        # heading text (without # markers)
    content: str        # body text (without heading)
    heading_line: int   # approximate line number in source
    index: int = 0      # sequential index


@dataclass
class CleaningReport:
    """Detailed report of what the cleaning pipeline did."""
    input_file: str = ""
    raw_chars: int = 0
    cleaned_chars: int = 0
    headers_stripped: int = 0
    subscripts_fixed: int = 0
    chars_normalized: int = 0
    chapters_found: int = 0
    code_blocks_detected: int = 0
    tables_detected: int = 0
    errors: List[str] = field(default_factory=list)
    output_files: Dict[str, str] = field(default_factory=dict)


class DocumentCleaner:
    """Cleaning pipeline: raw text → cleaned text → Markdown chapters."""

    PAGE_HEADER_RE = re.compile(
        r'^\s*Revised\s+\w+\s+\d+,\s+\d+\s+An\s+MCNP\s+Primer\s+\w+\s*$',
        re.MULTILINE,
    )
    # TOC page numbers are Roman numerals
    TOC_END_RE = re.compile(
        r'Revised\s+\w+\s+\d+,\s+\d+\s+An\s+MCNP\s+Primer\s+\d+\b',
    )
    CHAPTER_RE = re.compile(r'^(\d+)\s{2,}([A-Z].*)$', re.MULTILINE)
    SECTION_RE = re.compile(r'^(\d+\.\d+(?:\.\d+)?)\s+(.+)$')

    # MCNP card keywords (for code-block detection)
    MCNP_CARD = re.compile(
        r'\b(F\d+:[ENP]|E\d+|SDEF|MODE|NPS|VOID|PRINT|CUT|RAND|PHYS|'
        r'IMP:[ENP]|M\d+|C\d+|SP|DS|SI|SB|FM\d+|DE\d+|DF\d+|EM\d+)'
        r'(?:\s|[:=]|$)',
        re.IGNORECASE,
    )
    # Macrobodies that start a card
    MACROBODY = re.compile(
        r'^(BOX|RPP|SPH|RCC|RHP|HEX|REC|TRC|ELL|WED|ARB)\s',
    )
    # Cell definition line: <id> <material> <density> <surfaces>
    CELL_CARD = re.compile(r'^\d+\s+[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\s+[+-]?\d+')

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = Path(output_dir) if output_dir else (
            settings.data_dir / "markdown"
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.report = CleaningReport()

    # ── Step 1: Page header stripping ──────────────────────────────────────

    def strip_page_headers(self, text: str) -> str:
        """Remove page-number header lines."""
        count_before = len(self.PAGE_HEADER_RE.findall(text))
        result = self.PAGE_HEADER_RE.sub('', text)
        # Clean up blank lines left by removal
        result = re.sub(r'\n{3,}', '\n\n', result)
        self.report.headers_stripped = count_before
        logger.info(f"Stripped {count_before} page header lines")
        return result.strip()

    # ── Step 2: Unicode subscript / special char fixing ────────────────────

    def fix_subscripts(self, text: str) -> str:
        """Convert Unicode subscripts to underscore notation."""
        count = 0
        for char, repl in SUBSCRIPT_MAP.items():
            if char in text:
                count += text.count(char)
                text = text.replace(char, repl)
        for char, repl in MISC_CHAR_MAP.items():
            text = text.replace(char, repl)
        self.report.subscripts_fixed = count
        if count > 0:
            logger.info(f"Fixed {count} Unicode subscript characters")
        return text

    # ── Step 3: Whitespace normalization ───────────────────────────────────

    def normalize_whitespace(self, text: str) -> str:
        """Collapse excessive blank lines, trim trailing spaces."""
        lines = text.split('\n')
        result: List[str] = []
        blank_run = 0
        for line in lines:
            stripped = line.rstrip()
            if not stripped:
                blank_run += 1
                if blank_run <= 2:
                    result.append('')
            else:
                blank_run = 0
                result.append(stripped)
        out = '\n'.join(result)
        self.report.chars_normalized = len(text) - len(out)
        return out

    # ── Step 4: Full cleaning ──────────────────────────────────────────────

    def clean_text(self, text: str) -> str:
        """Apply all cleaning steps in sequence."""
        text = self.strip_page_headers(text)
        text = self.fix_subscripts(text)
        text = self.normalize_whitespace(text)
        return text

    # ── Step 5: Detect & skip front matter (TOC) ───────────────────────────

    def skip_front_matter(self, text: str) -> Tuple[str, str]:
        """Split text into front-matter and body at the first content page."""
        m = self.TOC_END_RE.search(text)
        if m:
            # First page-1 header marks transition from TOC to content
            pos = m.end()
            front = text[:pos].strip()
            body = text[pos:].lstrip('\n')
            return front, body
        return "", text

    # ── Step 6: Detect headings in body ────────────────────────────────────

    def _detect_headings(self, body: str) -> List[Tuple[int, str, int]]:
        """
        Scan body text and return list of (level, heading_text, line_index).
        Level 2 = chapter, Level 3 = section, Level 4 = sub-section.

        Chapters match lines like:  "1  Structure of the MCNP Input File"
        (number + 2+ spaces + capital-letter start, no trailing page number)

        Spurious chapter headings from table-of-contents entries are filtered
        via a density heuristic: real chapters are separated by > 15 lines,
        while TOC listings cluster tightly together.
        """
        headings: List[Tuple[int, str, int]] = []
        lines = body.split('\n')
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue

            # Chapter heading: number (single or double digit) + content
            # Avoid matching lines inside code blocks
            cm = re.match(r'^(\d+)\s+([A-Z].*)', stripped)
            if cm and not re.search(r'\d+\s*$', stripped.split()[-1] or ''):
                # Verify it's a heading (not too short, no $, not a cross-ref)
                if (len(stripped) > 5 and '$' not in stripped
                        and not re.match(r'^\d+[-–]\d+', stripped)  # "3-18"
                        and not '...' in stripped):
                    headings.append((2, stripped, idx))
                    continue

            # Section heading: "2.1 Surfaces – Block 2"
            sm = self.SECTION_RE.match(stripped)
            if sm and '$' not in stripped:
                headings.append((3, stripped, idx))

        # ── Filter out clustered false-positive chapter headings ──────────
        # Table-of-contents entries or table rows that look like headings
        # appear close together; real chapters are widely separated.
        ch = [(level, text, idx) for level, text, idx in headings if level == 2]
        if len(ch) >= 2:
            remove_idxs = set()
            for i in range(len(ch)):
                prev_gap = ch[i][2] - ch[i - 1][2] if i > 0 else float('inf')
                next_gap = ch[i + 1][2] - ch[i][2] if i < len(ch) - 1 else float('inf')
                if prev_gap < 15 or next_gap < 15:
                    remove_idxs.add(ch[i][2])
            headings = [h for h in headings if h[2] not in remove_idxs]

        return headings

    # ── Step 7: MCNP code-block detection ──────────────────────────────────

    def _is_code_line(self, line: str) -> bool:
        """Return True if a single line looks like MCNP input code."""
        stripped = line.strip()
        if not stripped or stripped.startswith('#') or stripped.startswith('```'):
            return False

        # Heuristic 1: contains $ as MCNP comment marker with data before it
        if '$' in stripped:
            parts = stripped.split('$', 1)
            data = parts[0].strip()
            if re.match(r'^[\d\s#()\-:;,.\w/*\'"]+$', data) and len(data) > 3:
                return True

        # Heuristic 2: MCNP card keyword
        if self.MCNP_CARD.search(stripped):
            return True

        # Heuristic 3: starts with a macrobody
        if self.MACROBODY.match(stripped):
            return True

        # Heuristic 4: cell definition pattern
        if self.CELL_CARD.match(stripped):
            return True

        return False

    def _wrap_code_blocks(self, text: str) -> str:
        """Wrap consecutive MCNP code lines in ``` fences."""
        lines = text.split('\n')
        result: List[str] = []
        in_code = False
        code_buffer: List[str] = []
        code_block_count = 0

        def flush_code():
            nonlocal in_code, code_buffer
            if code_buffer:
                result.append('```mcnp')
                result.extend(code_buffer)
                result.append('```')
                code_buffer = []
                in_code = False

        for line in lines:
            # A blank line inside a code block: keep accumulating (MCNP has
            # blank lines between card blocks). More than 2 blank lines = end.
            if in_code and not line.strip():
                code_buffer.append('')
                continue
            # If we have a blank-code-buffer and hit a non-code line, flush
            if in_code and not self._is_code_line(line):
                # Check if we've had too many blank lines
                trailing_blanks = 0
                for cl in reversed(code_buffer):
                    if cl.strip():
                        break
                    trailing_blanks += 1
                if trailing_blanks > 1 or line.strip().startswith('#'):
                    flush_code()
                else:
                    # The non-code line might still be part of the block
                    # (continuation or description). Let it drain.
                    code_buffer.append(line)
                    continue

            if self._is_code_line(line):
                if not in_code:
                    in_code = True
                    code_buffer = [line]
                else:
                    code_buffer.append(line)
                code_block_count = max(code_block_count, len(code_buffer))
            else:
                flush_code()
                result.append(line)

        flush_code()
        self.report.code_blocks_detected = code_block_count
        return '\n'.join(result)

    # ── Step 8: Text → Markdown ────────────────────────────────────────────

    def to_markdown(self, body: str) -> str:
        """
        Convert cleaned body text to Markdown.

        1. Detect headings and prepend ## / ###
        2. Wrap MCNP code examples in ``` fences
        3. Normalize final whitespace
        """
        # First pass: detect headings by line index
        headings_map: Dict[int, Tuple[int, str]] = {}  # line_idx → (level, text)
        lines = body.split('\n')
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            # Chapter
            cm = re.match(r'^(\d+)\s+([A-Z].*)', stripped)
            if (cm and '$' not in stripped
                    and not '...' in stripped
                    and not re.match(r'^\d+[-–]\d+', stripped)
                    and len(stripped) > 5):
                headings_map[idx] = (2, stripped)
                continue
            # Section
            sm = self.SECTION_RE.match(stripped)
            if sm and '$' not in stripped and len(stripped) > 5:
                headings_map[idx] = (3, stripped)

        # Second pass: build markdown lines
        md_lines: List[str] = []
        code_buffer: List[str] = []
        in_code = False

        def flush_md_code():
            nonlocal in_code, code_buffer
            if code_buffer:
                md_lines.append('```mcnp')
                md_lines.extend(code_buffer)
                md_lines.append('```')
                code_buffer = []
                in_code = False

        # ── Filter out clustered false-positive chapter headings ──────────
        # Table-of-contents entries that look like headings appear close
        # together; real chapters have substantial content between them.
        chapter_idxs = sorted(idx for idx, (lvl, _) in headings_map.items() if lvl == 2)
        if len(chapter_idxs) >= 2:
            spurious = set()
            for i, idx in enumerate(chapter_idxs):
                prev_gap = idx - chapter_idxs[i - 1] if i > 0 else float('inf')
                next_gap = chapter_idxs[i + 1] - idx if i < len(chapter_idxs) - 1 else float('inf')
                if prev_gap < 15 or next_gap < 15:
                    spurious.add(idx)
            for idx in spurious:
                del headings_map[idx]

        for idx, line in enumerate(lines):
            # Heading overrides everything (flush code block first)
            if idx in headings_map:
                flush_md_code()
                level, text = headings_map[idx]
                # Remove the original number from the heading, keep as prefix
                md_lines.append(f"{'#' * level} {text}")
                continue

            stripped = line.strip()
            if not stripped:
                flush_md_code()
                md_lines.append('')
                continue

            # Code detection
            if self._is_code_line(line):
                if not in_code:
                    in_code = True
                    code_buffer = [line]
                else:
                    code_buffer.append(line)
                continue

            # Inside a code block but hit non-code: flush
            if in_code:
                flush_md_code()

            md_lines.append(line)

        flush_md_code()
        return '\n'.join(md_lines)

    # ── Step 9: Split markdown into chapter files ──────────────────────────

    def split_chapters(self, md_text: str) -> List[ChapterSection]:
        """Split full markdown text into per-chapter sections."""
        chapters: List[ChapterSection] = []
        current: Optional[ChapterSection] = None
        current_lines: List[str] = []
        line_count = 0

        for line in md_text.split('\n'):
            line_count += 1
            hm = re.match(r'^(#{2,4})\s+(.+)$', line)
            if hm and hm.group(1) == '##':
                # Save previous
                if current:
                    current.content = '\n'.join(current_lines).strip()
                    chapters.append(current)
                level = len(hm.group(1))
                current = ChapterSection(
                    level=level,
                    heading=hm.group(2).strip(),
                    content='',
                    heading_line=line_count,
                    index=len(chapters) + 1,
                )
                current_lines = []
            elif current is not None:
                current_lines.append(line)

        if current:
            current.content = '\n'.join(current_lines).strip()
            chapters.append(current)

        self.report.chapters_found = len(chapters)
        logger.info(f"Split into {len(chapters)} chapters")
        return chapters

    def _chapter_slug(self, heading: str) -> str:
        """Create a filesystem-safe slug from a chapter heading."""
        slug = heading.lower()
        slug = re.sub(r'[^\w\s-]', '', slug)
        slug = re.sub(r'[-\s]+', '_', slug)
        return slug.strip('_')[:60]

    # ── Chapter recovery from front matter ──────────────────────────────────

    def _recover_chapter_from_front_matter(
        self, front: str, body: str
    ) -> Tuple[str, str]:
        """
        Check if a chapter heading (e.g. chapter 1) is stuck at the end of the
        front matter, before the first page-number header.  Some PDF parses put
        the chapter 1 heading before the first "Page 1" footer.  If found, move
        the heading and its content into the body.
        """
        if not front.strip():
            return front, body

        front_lines = front.rstrip('\n').split('\n')
        for i in range(len(front_lines) - 1, -1, -1):
            stripped = front_lines[i].strip()
            cm = re.match(r'^(\d+)\s+([A-Z].*)', stripped)
            if (cm and len(stripped) > 5 and '$' not in stripped
                    and not '...' in stripped
                    and not re.search(r'\d+\s*$', stripped.split()[-1] or '')):
                new_front = '\n'.join(front_lines[:i]).strip()
                recoved = '\n'.join(front_lines[i:])
                body = recoved + '\n' + body
                logger.info(
                    "Recovered chapter heading from front matter: "
                    f"'{stripped}'"
                )
                return new_front, body

        return front, body

    # ── Full pipeline ──────────────────────────────────────────────────────

    def process_parsed_text(
        self, raw_text: str, source_name: str = "document", metadata: Optional[Dict] = None
    ) -> Dict[str, Path]:
        """
        Run the full cleaning pipeline on parsed text.

        Returns dict with keys: raw_txt, cleaned_txt, md_combined, md_chapters
        """
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        name = f"{Path(source_name).stem}_{ts}"
        paths: Dict[str, Path] = {}

        self.report.input_file = source_name
        self.report.raw_chars = len(raw_text)

        # 1. Save raw text (full, with TOC and page headers preserved)
        raw_path = self.output_dir / f"01_raw_{source_name}.txt"
        raw_path.write_text(raw_text, encoding='utf-8')
        paths['raw_txt'] = raw_path
        logger.info(f"Raw text saved: {raw_path}")

        # 2. Separate front matter (title/TOC) from body — must be done BEFORE
        #    cleaning since skip_front_matter() relies on page-header lines
        #    that are still present in the raw text.
        front, body = self.skip_front_matter(raw_text)

        # 2b. Recover any chapter heading that fell just before the page-1
        #     header (common for chapter 1 when its heading is above the
        #     first page footer).
        front, body = self._recover_chapter_from_front_matter(front, body)

        # 3. Clean only the body text
        cleaned = self.clean_text(body)
        self.report.cleaned_chars = len(cleaned)

        cleaned_path = self.output_dir / f"02_cleaned_{source_name}.txt"
        cleaned_path.write_text(cleaned, encoding='utf-8')
        paths['cleaned_txt'] = cleaned_path
        logger.info(f"Cleaned text saved: {cleaned_path}")

        # 4. Convert cleaned body to Markdown
        md_full = self.to_markdown(cleaned)
        md_combined_path = self.output_dir / f"03_full_{source_name}.md"
        md_combined_path.write_text(md_full, encoding='utf-8')
        paths['md_combined'] = md_combined_path
        logger.info(f"Combined markdown saved: {md_combined_path}")

        # 5. Prepend front matter as markdown (commented out)
        if front.strip():
            front_md = "\n".join(
                f"> {l}" for l in front.split('\n') if l.strip()
            )
            md_full_with_front = f"<!-- Front matter -->\n{front_md}\n\n---\n\n{md_full}"
            md_front_path = self.output_dir / f"03_full_with_front_{source_name}.md"
            md_front_path.write_text(md_full_with_front, encoding='utf-8')
            paths['md_with_front'] = md_front_path

        # 6. Split into per-chapter files
        chapters = self.split_chapters(md_full)
        chapter_dir = self.output_dir / f"chapters_{source_name}"
        chapter_dir.mkdir(exist_ok=True)
        chapter_paths: List[Path] = []

        for ch in chapters:
            # Render chapter number prefix
            ch_num_match = re.match(r'^(\d+)', ch.heading)
            ch_num = ch_num_match.group(1).zfill(2) if ch_num_match else f"{ch.index:02d}"
            slug = self._chapter_slug(ch.heading)
            filename = f"ch{ch_num}_{slug}.md"
            ch_path = chapter_dir / filename

            ch_content = f"{'#' * ch.level} {ch.heading}\n\n{ch.content}\n"
            ch_path.write_text(ch_content, encoding='utf-8')
            chapter_paths.append(ch_path)

        paths['chapters'] = chapter_dir
        logger.info(f"Generated {len(chapters)} chapter markdown files in {chapter_dir}")

        # 7. Save cleaning report
        self.report.output_files = {k: str(v) for k, v in paths.items()}
        report_path = self.output_dir / f"04_report_{source_name}.json"
        report_data = {
            "input_file": self.report.input_file,
            "raw_chars": self.report.raw_chars,
            "cleaned_chars": self.report.cleaned_chars,
            "headers_stripped": self.report.headers_stripped,
            "subscripts_fixed": self.report.subscripts_fixed,
            "chars_saved": self.report.chars_normalized,
            "chapters_found": self.report.chapters_found,
            "code_blocks_detected": self.report.code_blocks_detected,
            "output_files": self.report.output_files,
        }
        report_path.write_text(
            json.dumps(report_data, indent=2, ensure_ascii=False), encoding='utf-8'
        )
        paths['report'] = report_path
        logger.info(f"Cleaning report saved: {report_path}")

        # 8. Print summary
        print("\n" + "=" * 60)
        print("Cleaning Pipeline Summary")
        print("=" * 60)
        print(f"  Raw text:        {self.report.raw_chars:,} chars")
        print(f"  Cleaned text:    {self.report.cleaned_chars:,} chars")
        print(f"  Headers removed: {self.report.headers_stripped}")
        print(f"  Subscripts fixed:{self.report.subscripts_fixed}")
        print(f"  Chapters found:  {self.report.chapters_found}")
        print(f"  Code blocks:     ~{self.report.code_blocks_detected} lines")
        print(f"  Output dir:      {self.output_dir}")
        print("=" * 60)

        return paths

    def process_parsed_file(self, json_path: Path) -> Dict[str, Path]:
        """Load a parsed JSON cache file and run the full pipeline."""
        logger.info(f"Loading parsed file: {json_path}")
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        raw_text = data.get('text', '')
        if not raw_text:
            raise ValueError(f"No 'text' field in {json_path}")

        metadata = data.get('metadata', {})
        source_name = Path(metadata.get('source', json_path.stem)).stem

        return self.process_parsed_text(raw_text, source_name, metadata)

    def process_parsed_txt(self, txt_path: Path) -> Dict[str, Path]:
        """Load a parsed TXT cache file and run the full pipeline."""
        logger.info(f"Loading parsed text: {txt_path}")
        raw_text = txt_path.read_text(encoding='utf-8')
        source_name = txt_path.stem
        return self.process_parsed_text(raw_text, source_name)


# ── Convenience function ──────────────────────────────────────────────────

def clean_parsed_file(json_path: Path) -> Dict[str, Path]:
    """Convenience: one-call to clean a parsed JSON file."""
    cleaner = DocumentCleaner()
    return cleaner.process_parsed_file(json_path)


def clean_parsed_text(text: str, source_name: str = "document") -> Dict[str, Path]:
    """Convenience: one-call to clean arbitrary text."""
    cleaner = DocumentCleaner()
    return cleaner.process_parsed_text(text, source_name)


# ── CLI ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    parser = argparse = __import__('argparse')
    ap = argparse.ArgumentParser(description="Clean parsed MCNP document text")
    ap.add_argument("input", help="Path to parsed JSON or TXT file")
    ap.add_argument("--output-dir", help="Output directory for cleaned files")
    args = ap.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"Error: file not found: {in_path}")
        sys.exit(1)

    cleaner = DocumentCleaner(
        output_dir=Path(args.output_dir) if args.output_dir else None
    )

    if in_path.suffix == '.json':
        cleaner.process_parsed_file(in_path)
    else:
        cleaner.process_parsed_txt(in_path)
