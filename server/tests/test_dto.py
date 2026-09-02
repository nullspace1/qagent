from server.src.dto import Dependencies


def test_dependencies_accepts_and_serializes_arbitrary_json_fields() -> None:
    dependencies = Dependencies.model_validate(
        {
            "customer_id": "customer-1",
            "options": {"enabled": True},
            "weights": [1, 2, 3],
        }
    )

    assert dependencies.model_dump(mode="json") == {
        "customer_id": "customer-1",
        "options": {"enabled": True},
        "weights": [1, 2, 3],
    }
