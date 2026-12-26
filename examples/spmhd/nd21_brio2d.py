"""Render the released planar Brio–Wu profiles on the shared shock panels."""


class Brio2DFrames:
    def __init__(self, root, label):
        from brio_wu_plot import BrioWuProfiles

        self.profile = BrioWuProfiles(root, {}, paper=True)
        self.profile.caseTitle = f'{label}   /   2D Brio–Wu'

    def draw(self, row, step):
        self.profile.draw(row, float(row['time']), step)

    def close(self):
        self.profile.close()
