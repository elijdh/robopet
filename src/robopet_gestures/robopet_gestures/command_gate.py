"""Map stable classifier labels to one-shot movement requests.

Each command is sent once when its sign is first held; fsm_node keeps the car
in that state until a different command arrives. Lowering the hand sends
nothing. Once no mapped sign has been seen for loss_timeout, the latch is
cleared, so showing the same sign again sends it again.
"""
class CommandGate:
    def __init__(self, mapping, loss_timeout=1.0):
        self.mapping = mapping
        self.loss_timeout = loss_timeout
        self.last_valid = None
        self.latched = None

    def update(self, label, now):
        command = self.mapping.get(label)
        if command:
            self.last_valid = now
            if command != self.latched:
                self.latched = command
                return command
            return None
        if self.last_valid is None or now - self.last_valid >= self.loss_timeout:
            self.latched = None
        return None
