"""Plot style shared by the four figures. Importing this module selects the Agg backend and sets the style."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

__all__ = ["plt"]
