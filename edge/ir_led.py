from __future__ import annotations

import logging


LOGGER = logging.getLogger("edge")


class IrLedController:
    def __init__(self, config: dict):
        self.enabled = bool(config.get("enabled", False))
        self.pin = config.get("gpio_pin")
        self._led = None

        if not self.enabled:
            return
        try:
            from gpiozero import LED

            self._led = LED(int(self.pin))
        except Exception as exc:
            LOGGER.warning("IR LED GPIO disabled: %s", exc)
            self.enabled = False

    def on(self) -> None:
        if self._led is not None:
            self._led.on()

    def off(self) -> None:
        if self._led is not None:
            self._led.off()

    def close(self) -> None:
        if self._led is not None:
            self._led.off()
            self._led.close()
