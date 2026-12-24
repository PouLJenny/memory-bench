"""Parse and format the dates used by the benchmark histories."""

from datetime import datetime, timezone
import re


def parse_time(text: str) -> datetime:
    """Parse a benchmark date as a naive UTC datetime."""
    s = text.strip() if isinstance(text, str) else ""
    match = re.fullmatch(r"(\d{4}/\d{2}/\d{2}) \([A-Za-z]{3}\) (\d{1,2}:\d{2})", s)
    try:
        if match:
            return datetime.strptime(f"{match.group(1)} {match.group(2)}", "%Y/%m/%d %H:%M")
        if re.fullmatch(r"\d{1,2}:\d{2} [AaPp][Mm] on \d{1,2} [A-Za-z]+, \d{4}", s):
            return datetime.strptime(s.lower(), "%I:%M %p on %d %B, %Y")
        if re.match(r"\d{4}-\d{2}-\d{2}", s):
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is not None:
                dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
            return dt
    except ValueError:
        pass
    raise ValueError(f"Unparseable timestamp format: {text!r}")


def fmt_utc(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
