"""Check the HighGUI interaction contract without opening a desktop in CI."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import main


class GuiTests(unittest.TestCase):
    def test_sliders_and_save_with_no_detection(self):
        args = SimpleNamespace(blur=5, low=50, high=150, block=31, c=10, out=Path('output'))
        image = np.zeros((200, 200, 3), np.uint8)
        with patch.object(main, 'cv2') as gui, patch.object(main, 'save') as save:
            gui.getWindowProperty.return_value = 1
            gui.getTrackbarPos.side_effect = [2, 50, 150, 4, 151, 150]
            gui.waitKey.side_effect = [ord('s'), ord('q')]
            main.gui(image, args)
            gui.setTrackbarPos.assert_called_once_with('high', 'Controls', 152)
            self.assertEqual(gui.imshow.call_count, 10)
            self.assertEqual(len({c.args[1:] for c in gui.moveWindow.call_args_list}), 6)
            save.assert_not_called()
            gui.destroyAllWindows.assert_called_once()
