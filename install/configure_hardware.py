"""Reserve onboard PWM for the matrix; takes effect after reboot."""
from pathlib import Path
import sys

BLOCK = '[all]\n# Arcade Clock: hardware PWM reserves the onboard audio peripheral.\ndtparam=audio=off\n'


def configure_boot(path: Path) -> None:
    text = path.read_text(encoding='utf-8')
    if text.endswith(BLOCK):
        return
    path.write_text(text.rstrip() + '\n\n' + BLOCK, encoding='utf-8', newline='\n')


if __name__ == '__main__':
    configure_boot(Path(sys.argv[1]) if len(sys.argv)>1 else Path('/boot/firmware/config.txt'))
