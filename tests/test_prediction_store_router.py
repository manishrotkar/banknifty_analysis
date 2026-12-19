import os
import unittest
from types import SimpleNamespace

os.environ.setdefault(
    "DJANGO_SETTINGS_MODULE",
    "isoquant_django.settings",
)

import django
django.setup()

from django.conf import settings
from isoquant_django.db_routers import PredictionStoreRouter


def model(app_label):
    return SimpleNamespace(_meta=SimpleNamespace(app_label=app_label))


class PredictionStoreRouterTests(unittest.TestCase):

    def setUp(self):
        self.router = PredictionStoreRouter()

    def test_prediction_database_configuration(self):
        self.assertIn("prediction", settings.DATABASES)
        self.assertEqual(
            settings.DATABASES["prediction"]["NAME"],
            "isoquant_prediction",
        )

    def test_prediction_models_route_to_prediction(self):
        obj = model("prediction_store")
        self.assertEqual(self.router.db_for_read(obj), "prediction")
        self.assertEqual(self.router.db_for_write(obj), "prediction")

    def test_other_models_are_not_routed_to_prediction(self):
        self.assertIsNone(self.router.db_for_read(model("chain")))
        self.assertIsNone(self.router.db_for_write(model("options_store")))

    def test_only_prediction_app_migrates_to_prediction_database(self):
        self.assertTrue(
            self.router.allow_migrate("prediction", "prediction_store")
        )
        self.assertFalse(self.router.allow_migrate("prediction", "chain"))
        self.assertFalse(
            self.router.allow_migrate("prediction", "options_store")
        )

    def test_prediction_app_cannot_migrate_to_other_databases(self):
        self.assertFalse(
            self.router.allow_migrate("default", "prediction_store")
        )
        self.assertFalse(
            self.router.allow_migrate("options", "prediction_store")
        )

    def test_prediction_relations_are_isolated(self):
        self.assertTrue(
            self.router.allow_relation(
                model("prediction_store"),
                model("prediction_store"),
            )
        )
        self.assertFalse(
            self.router.allow_relation(
                model("prediction_store"),
                model("chain"),
            )
        )
        self.assertIsNone(
            self.router.allow_relation(
                model("chain"),
                model("options_store"),
            )
        )


if __name__ == "__main__":
    unittest.main()
