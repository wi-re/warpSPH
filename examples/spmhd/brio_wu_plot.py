"""VisPy profiles for the central Brio–Wu wave fan."""

from warpSPH.cases.common.profileVispy import VispyProfiles


class BrioWuProfiles(VispyProfiles):
    def __init__(self, path, reference, *, paper=False, tube='mshk1'):
        self.caseTitle = 'Brio–Wu shock tube'
        self.path = path
        self.reference = reference
        panels = (
            ('rho', 'Density', (0., 1.1)), ('p', 'Gas pressure', (0., 1.1)),
            ('vx', 'Normal velocity', (-0.2, 1.)), ('vy', 'Transverse velocity', (-1.6, 0.4)),
            ('By', 'Transverse field', (-1.2, 1.2)),
            ('u', 'Thermal energy', (0.5, 2.5)) if paper else ('Bx', 'Normal field', (0.6, 0.9)),
        )
        if paper and reference.get('figure', 2) == 3:
            limits = ((0., 1.1), (0., 1.1), (-.1, .9), (-1.2, .2), (-.1, 1.1), (.5, 2.))
            panels = [(k, label, span) for (k, label, _), span in zip(panels, limits, strict=True)]
        if tube == 'mshk3':
            limits = ((.9, 2.), (.8, 2.6), (-.1, 1.3), (-.4, .4), (.9, 1.9), (1., 2.2))
            panels = [(k, label, span) for (k, label, _), span in zip(panels, limits, strict=True)]
            panels += [('vz', 'Velocity z', (-.1, .6)), ('Bz', 'Magnetic field z', (.3, 1.1))]
        elif tube == 'mshk7':
            limits = ((0., 4.), (0., 180.), (-11., 11.), (-2., 2.), (1., 6.), (0., 90.))
            panels = [(k, label, span) for (k, label, _), span in zip(panels, limits, strict=True)]
        super().__init__(panels, (-.5, .5), columns=2, paper=paper,
                         xLabel='x (initial jump at 0)')
        self.canvas = self._canvas

    def draw(self, profile, time, step, *, final=False):
        showReference = final and self.reference is not None
        subtitle = '    |    Line = numerical reference' if showReference else ''
        if self.paper and showReference:
            subtitle = f"    |    Orange = Fig. {self.reference.get('figure', 2)} dots"
        self.update(profile, f'{self.caseTitle}    |    t = {time:.4f}{subtitle}',
                    reference=self.reference if showReference else None)
        self.export(self.path / f'frame_{step:06d}.png')
