from replicate.run import refresh_data, run


def main() -> None:
    refresh_data()
    import json

    print(json.dumps(run(), indent=2))


if __name__ == "__main__":
    main()
