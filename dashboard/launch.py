"""
Lanzador inteligente de ATLAS Lab.
- Si el servidor YA esta corriendo -> solo abre el navegador (no duplica).
- Si no -> lo arranca en segundo plano (sin ventana de consola) y abre el navegador.
"""
import socket
import subprocess
import time
import webbrowser

HOST, PORT = "127.0.0.1", 5000
PYW = r"D:\ATLAS\envs\atlas\pythonw.exe"
APP = r"D:\ATLAS\dashboard\app.py"
URL = f"http://{HOST}:{PORT}"


def is_up():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((HOST, PORT)) == 0


def main():
    if not is_up():
        # DETACHED_PROCESS (0x8) | CREATE_NEW_PROCESS_GROUP (0x200):
        # el servidor sobrevive aunque se cierre este lanzador.
        subprocess.Popen([PYW, APP], creationflags=0x00000008 | 0x00000200, close_fds=True)
        for _ in range(50):  # espera hasta ~15s a que levante
            if is_up():
                break
            time.sleep(0.3)
    webbrowser.open(URL)


if __name__ == "__main__":
    main()
