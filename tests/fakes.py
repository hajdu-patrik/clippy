import subprocess


class FakeProc:
    def __init__(self, out="", err="", code=0, hang=False, write=None):
        self.out, self.err, self.returncode, self.hang, self.write = out, err, code, hang, write
        self.pid, self.fed = 4242, None

    def communicate(self, data=None, timeout=None):
        if data is not None:
            self.fed = data.decode("utf-8")
        if self.hang and timeout:
            self.hang = False
            raise subprocess.TimeoutExpired("tool", timeout)
        if self.write:
            self.write()
        return self.out.encode("utf-8"), self.err.encode("utf-8")
