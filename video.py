
class Video():
    def __init__(self, path,title):
        self.path = path
        self.title = title
        self.extension = path.split('.')[-1]