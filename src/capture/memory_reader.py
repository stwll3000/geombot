"""Memory reader for Geometry Dash process."""

import logging
import sys
from typing import Optional, Dict, Any

if sys.platform == "win32":
    try:
        import pymem
        import pymem.exception

        PYMEM_AVAILABLE = True
    except ImportError:
        PYMEM_AVAILABLE = False
        pymem = None
else:
    PYMEM_AVAILABLE = False
    pymem = None


logger = logging.getLogger(__name__)


class GDMemoryReader:
    """Reads game state from Geometry Dash process memory."""

    # Memory offsets for GD 2.11 Steam version
    BASE_ADDRESS = 0x3222D0
    OFFSETS = {
        "progress": 0x164,  # float: level progress (0-1)
        "pos_x": 0x67C,  # float: player X position
        "pos_y": 0x680,  # float: player Y position
        "vel_y": 0x684,  # float: player Y velocity
        "is_dead": 0x39C,  # int: death state (1 = dead)
        "mode": 0x638,  # int: player mode (0=cube, 1=ship, etc.)
    }

    MODE_NAMES = {
        0: "cube",
        1: "ship",
        2: "wave",
        3: "ball",
        4: "spider",
        5: "robot",
    }

    def __init__(self, process_name: str = "GeometryDash.exe") -> None:
        """Initialize GDMemoryReader.

        Args:
            process_name: Name of the GD process

        Raises:
            RuntimeError: If pymem is not available
        """
        if not PYMEM_AVAILABLE:
            raise RuntimeError(
                "pymem is not available. Install with: pip install pymem\n"
                "Note: Memory reading is only supported on Windows."
            )

        self.process_name = process_name
        self._pm: Optional[pymem.Pymem] = None
        self._base_address: Optional[int] = None

        logger.info(f"Initialized GDMemoryReader for process: {process_name}")

    def attach(self, pid: Optional[int] = None) -> None:
        """Attach to Geometry Dash process.

        Args:
            pid: Process ID. If None, searches by process name

        Raises:
            pymem.exception.ProcessNotFound: If process not found
        """
        try:
            if pid is not None:
                self._pm = pymem.Pymem()
                self._pm.open_process_from_id(pid)
                logger.info(f"Attached to process PID: {pid}")
            else:
                self._pm = pymem.Pymem(self.process_name)
                logger.info(f"Attached to process: {self.process_name}")

            # Get base address
            self._base_address = self._pm.base_address + self.BASE_ADDRESS
            logger.info(f"Base address: 0x{self._base_address:X}")

        except pymem.exception.ProcessNotFound as e:
            logger.error(f"Process not found: {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to attach to process: {e}")
            raise

    def detach(self) -> None:
        """Detach from process."""
        if self._pm is not None:
            try:
                self._pm.close_process()
                logger.info("Detached from process")
            except Exception as e:
                logger.warning(f"Error detaching from process: {e}")
            finally:
                self._pm = None
                self._base_address = None

    def read_float(self, offset: int) -> float:
        """Read float value from memory.

        Args:
            offset: Memory offset from base address

        Returns:
            Float value

        Raises:
            RuntimeError: If not attached to process
        """
        if self._pm is None or self._base_address is None:
            raise RuntimeError("Not attached to process. Call attach() first.")

        try:
            address = self._base_address + offset
            value = self._pm.read_float(address)
            return value
        except Exception as e:
            logger.error(f"Failed to read float at offset 0x{offset:X}: {e}")
            return 0.0

    def read_int(self, offset: int) -> int:
        """Read integer value from memory.

        Args:
            offset: Memory offset from base address

        Returns:
            Integer value

        Raises:
            RuntimeError: If not attached to process
        """
        if self._pm is None or self._base_address is None:
            raise RuntimeError("Not attached to process. Call attach() first.")

        try:
            address = self._base_address + offset
            value = self._pm.read_int(address)
            return value
        except Exception as e:
            logger.error(f"Failed to read int at offset 0x{offset:X}: {e}")
            return 0

    def get_game_state(self) -> Dict[str, Any]:
        """Read current game state from memory.

        Returns:
            Dictionary with game state values
        """
        if self._pm is None:
            logger.warning("Not attached to process")
            return {}

        try:
            progress = self.read_float(self.OFFSETS["progress"])
            pos_x = self.read_float(self.OFFSETS["pos_x"])
            pos_y = self.read_float(self.OFFSETS["pos_y"])
            vel_y = self.read_float(self.OFFSETS["vel_y"])
            is_dead = self.read_int(self.OFFSETS["is_dead"])
            mode_id = self.read_int(self.OFFSETS["mode"])

            mode_name = self.MODE_NAMES.get(mode_id, "unknown")

            state = {
                "progress": progress * 100.0,  # Convert to percentage
                "x": pos_x,
                "y": pos_y,
                "vel_y": vel_y,
                "is_dead": bool(is_dead),
                "mode": mode_name,
            }

            logger.debug(f"Game state: {state}")
            return state

        except Exception as e:
            logger.error(f"Failed to read game state: {e}")
            return {}

    def is_attached(self) -> bool:
        """Check if attached to process.

        Returns:
            True if attached, False otherwise
        """
        return self._pm is not None

    def __enter__(self) -> "GDMemoryReader":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.detach()

    def __repr__(self) -> str:
        """Return string representation."""
        status = "attached" if self.is_attached() else "detached"
        return f"GDMemoryReader(process='{self.process_name}', status={status})"


class VisionBasedReader:
    """Fallback reader using vision-based state detection."""

    def __init__(self, state_detector) -> None:
        """Initialize VisionBasedReader.

        Args:
            state_detector: StateDetector instance
        """
        self.state_detector = state_detector
        self._last_frame: Optional[Any] = None

        logger.info("Initialized VisionBasedReader (fallback mode)")

    def attach(self, pid: Optional[int] = None) -> None:
        """Dummy attach method for compatibility."""
        logger.info("VisionBasedReader does not require process attachment")

    def detach(self) -> None:
        """Dummy detach method for compatibility."""
        pass

    def get_game_state(self, frame: Any) -> Dict[str, Any]:
        """Get game state from frame analysis.

        Args:
            frame: Current game frame

        Returns:
            Dictionary with game state values
        """
        self._last_frame = frame

        try:
            progress = self.state_detector.get_progress_percentage(frame)
            is_dead = self.state_detector.is_dead(frame)
            mode = self.state_detector.get_player_mode(frame)
            position = self.state_detector.get_player_position(frame)

            state = {
                "progress": progress,
                "x": position[0] if position else 0,
                "y": position[1] if position else 0,
                "vel_y": 0.0,  # Cannot determine from vision
                "is_dead": is_dead,
                "mode": mode or "unknown",
            }

            return state

        except Exception as e:
            logger.error(f"Failed to get game state from vision: {e}")
            return {}

    def is_attached(self) -> bool:
        """Always returns True for compatibility."""
        return True

    def __enter__(self) -> "VisionBasedReader":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.detach()

    def __repr__(self) -> str:
        """Return string representation."""
        return "VisionBasedReader(mode=fallback)"
