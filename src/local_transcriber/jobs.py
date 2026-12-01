class JobPausedError(Exception):
    pass


class Job:
    def __init__(self, storage, scope, identifier, checkpoint):
        self.storage = storage
        self.scope = scope
        self.identifier = identifier
        self.checkpoint = checkpoint

    def check(self):
        record = self.storage.get(self.scope, self.identifier)
        if not record or record["state"] != "running":
            raise JobPausedError

    def save(self, key, value):
        self.checkpoint[key] = value
        self.storage.save_checkpoint(self.identifier, self.checkpoint)
