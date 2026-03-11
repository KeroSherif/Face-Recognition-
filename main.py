"""Entry point for Smart Face Recognition Studio."""

from tkinter import Tk
from gui.app import SmartFaceGUI


def main():
    root = Tk()
    SmartFaceGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
