"""Запуск локального приложения из Проводника Windows."""
import http.client
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


def free_port():
    for port in range(8501, 8521):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("Все локальные порты с 8501 по 8520 заняты.")


def ready(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        conn.request("GET", "/_stcore/health")
        response = conn.getresponse()
        return response.status == 200 and response.read() == b"ok"
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def main():
    port = free_port()
    url = f"http://127.0.0.1:{port}/"
    app = Path(__file__).with_name("app.py")
    server = subprocess.Popen([
        sys.executable, "-B", "-m", "streamlit", "run", str(app),
        "--server.address=127.0.0.1", f"--server.port={port}",
        "--server.headless=true", "--browser.gatherUsageStats=false",
    ])
    try:
        deadline = time.monotonic() + 45
        while not ready(port):
            if server.poll() is not None:
                print("Streamlit завершился до запуска. Проверьте сообщения выше.")
                return 1
            if time.monotonic() >= deadline:
                print("Сервер не ответил за 45 секунд.")
                return 1
            time.sleep(0.25)

        print(f"Приложение готово. Адрес для браузера — {url}")
        print("Для остановки нажмите Ctrl+C.")
        try:
            os.startfile(url)
        except OSError:
            print("Автоматически открыть браузер не удалось. Откройте адрес выше вручную.")
        return server.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        if server.poll() is None:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    sys.exit(main())
