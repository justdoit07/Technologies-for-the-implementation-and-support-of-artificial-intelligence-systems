from pathlib import Path
from secrets import token_hex


def main():
    path = Path(__file__).resolve().parents[1] / ".env"
    try:
        with path.open("x", encoding="utf-8") as file:
            file.write(f"POSTGRES_PASSWORD={token_hex(20)}\n")
            file.write(f"GRAFANA_PASSWORD={token_hex(20)}\n")
    except FileExistsError:
        print("Файл .env уже существует. Пароли сохранены без изменений.")
    else:
        print("Пароли созданы в .env. Этот файл нужен только на вашем компьютере.")


if __name__ == "__main__":
    main()
