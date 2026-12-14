"""Shared colors for dashboard visuals."""

# Accent colors used in categorical series and maps.
PURPLE = "#AE7CFF"
BLUE = "#2C73D2"
OCEAN = "#72BAE6"
CYAN = "#178FBB"
TEAL = "#1BB2BF"
GREEN = "#02B488"

# Shared chart palette and foreground, grid, background, and selection colors.
PALETTE = (PURPLE, BLUE, OCEAN, CYAN, TEAL, GREEN)
INK = "#20283D"
MUTED = "#65738C"
GRID = "#E1E9F3"
PAPER = "#FFFFFF"
HIGHLIGHT = "#4E2D72"

# Use the same group colors wherever a chart encodes GDP terciles.
GDP_COLORS = {"Lower GDP": PURPLE, "Middle GDP": GREEN, "Higher GDP": BLUE}
