class OptionsStoreRouter:
    """Route options_store models exclusively to the options database."""

    app_label = "options_store"
    database_alias = "options"

    def db_for_read(self, model, **hints):
        if model._meta.app_label == self.app_label:
            return self.database_alias
        return None

    def db_for_write(self, model, **hints):
        if model._meta.app_label == self.app_label:
            return self.database_alias
        return None

    def allow_relation(self, obj1, obj2, **hints):
        app1 = obj1._meta.app_label
        app2 = obj2._meta.app_label

        if self.app_label in (app1, app2):
            return app1 == app2 == self.app_label

        return None

    def allow_migrate(self, db, app_label, model_name=None, **hints):
        if app_label == self.app_label:
            return db == self.database_alias

        if db == self.database_alias:
            return False

        return None


class PredictionStoreRouter:
    """Route prediction_store models exclusively to the prediction database."""

    app_label = "prediction_store"
    database_alias = "prediction"

    def db_for_read(self, model, **hints):
        if model._meta.app_label == self.app_label:
            return self.database_alias
        return None

    def db_for_write(self, model, **hints):
        if model._meta.app_label == self.app_label:
            return self.database_alias
        return None

    def allow_relation(self, obj1, obj2, **hints):
        app1 = obj1._meta.app_label
        app2 = obj2._meta.app_label

        if self.app_label in (app1, app2):
            return app1 == app2 == self.app_label

        return None

    def allow_migrate(self, db, app_label, model_name=None, **hints):
        if app_label == self.app_label:
            return db == self.database_alias

        if db == self.database_alias:
            return False

        return None


class RLAgentRouter:
    """Keep RL agent records in an independent database."""

    app_label = "rl_prediction"
    database_alias = "rl"

    def db_for_read(self, model, **hints):
        if model._meta.app_label == self.app_label:
            return self.database_alias
        return None

    def db_for_write(self, model, **hints):
        if model._meta.app_label == self.app_label:
            return self.database_alias
        return None

    def allow_relation(self, obj1, obj2, **hints):
        if self.app_label in (
            obj1._meta.app_label,
            obj2._meta.app_label,
        ):
            return (
                obj1._meta.app_label == self.app_label
                and obj2._meta.app_label == self.app_label
            )
        return None

    def allow_migrate(self, db, app_label, model_name=None, **hints):
        if app_label == self.app_label:
            return db == self.database_alias
        if db == self.database_alias:
            return False
        return None


class HistoricalOptionsRouter:
    """Route historical option recovery models exclusively to their database."""

    app_label = "historical_options_store"
    database_alias = "historical_options"

    def db_for_read(self, model, **hints):
        if model._meta.app_label == self.app_label:
            return self.database_alias
        return None

    def db_for_write(self, model, **hints):
        if model._meta.app_label == self.app_label:
            return self.database_alias
        return None

    def allow_relation(self, obj1, obj2, **hints):
        app1 = obj1._meta.app_label
        app2 = obj2._meta.app_label

        if self.app_label in (app1, app2):
            return app1 == app2 == self.app_label

        return None

    def allow_migrate(self, db, app_label, model_name=None, **hints):
        if app_label == self.app_label:
            return db == self.database_alias

        if db == self.database_alias:
            return False

        return None


class NiftySuiteRouter:
    """Route nifty_suite models exclusively to the isolated `nifty` database."""

    app_label = "nifty_suite"
    database_alias = "nifty"

    def db_for_read(self, model, **hints):
        if model._meta.app_label == self.app_label:
            return self.database_alias
        return None

    def db_for_write(self, model, **hints):
        if model._meta.app_label == self.app_label:
            return self.database_alias
        return None

    def allow_relation(self, obj1, obj2, **hints):
        app1 = obj1._meta.app_label
        app2 = obj2._meta.app_label

        if self.app_label in (app1, app2):
            return app1 == app2 == self.app_label

        return None

    def allow_migrate(self, db, app_label, model_name=None, **hints):
        if app_label == self.app_label:
            return db == self.database_alias

        if db == self.database_alias:
            return False

        return None

