"""Month arithmetic and the publication lag."""

PUBLICATION_LAG = 3  # January's forecast, made in late December, can use October
WINDOW = 12


def shift(month, by):
    y, m = map(int, month.split("-"))
    i = y * 12 + m - 1 + by
    return f"{i // 12}-{i % 12 + 1:02d}"


def month_range(first, last):
    out = [first]
    while out[-1] < last:
        out.append(shift(out[-1], 1))
    return out


def history_months(month):
    """The 12 months of published data available when `month` is forecast."""
    return month_range(shift(month, -PUBLICATION_LAG - WINDOW + 1), shift(month, -PUBLICATION_LAG))


def season_months(month, first):
    """The same calendar month in earlier years, as far back as `first`."""
    out, m = [], shift(month, -12)
    while m >= first:
        out.append(m)
        m = shift(m, -12)
    return out
