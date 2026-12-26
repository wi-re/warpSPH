"""VisPy profile panels shared by the normal and reference case renderers."""

import os

import numpy as np


class VispyProfiles:
    _tickFractions = (0., .5, 1.)

    def __init__(self, panels, xlim, *, columns=3, paper=False, appBackend=None,
                 xLabel='x'):
        from vispy import app, scene

        if appBackend or (not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY')):
            app.use_app(appBackend or 'egl')
        self.paper = paper
        self.xlim = xlim
        rows = (len(panels) + columns - 1) // columns
        # Keep both canvas dimensions even for the normal H.264 video export.
        width, height = 960 + 460 * (columns - 2), 690 + 190 * (rows - 3)
        self._canvas = scene.SceneCanvas(size=(width, height), bgcolor='#101d2c',
                                        show=False, resizable=False)
        self._backend_instance = self
        parent = self._canvas.scene
        self.title = scene.visuals.Text('', pos=(47, 30), anchor_x='left',
                                        font_size=17, color='white', parent=parent)
        # VisPy builds a glyph atlas and a shader for each text visual.
        # Batch labels with the same style and draw the grid in one call.
        origins = [(103 + 460 * (i % columns), 88 + 191 * (i // columns))
                   for i in range(len(panels))]
        fractions = self._tickFractions
        tickPositions = [(x, y + 128 * (1 - f)) for x, y in origins for f in fractions]
        grid = [(x + dx, y) for x, y in tickPositions for dx in (0, 347)]
        scene.visuals.Line(pos=np.asarray(grid, dtype='f'), connect='segments',
                           color='#405467', parent=parent)
        scene.visuals.Text([label for _, label, _ in panels],
                           pos=[(x, y - 19) for x, y in origins], anchor_x='left',
                           color='white', parent=parent)
        self.ticks = scene.visuals.Text('',
                                        pos=[(x - 10, y) for x, y in tickPositions], anchor_x='right',
                                        color='#ccdbe8', parent=parent)
        labels = [f'{xlim[0] + f * (xlim[1] - xlim[0]):g}' for f in fractions]
        scene.visuals.Text(labels * len(panels),
                           pos=[(x + 347 * f, y + 146) for x, y in origins for f in fractions],
                           color='#ccdbe8', parent=parent)
        self.panels = []
        for (key, _, limits), (x0, y0) in zip(panels, origins, strict=True):
            points = scene.visuals.Markers(parent=parent)
            line = scene.visuals.Line(color='#ffbc70' if paper else '#e0e8ef',
                                      width=2 if paper else 1, parent=parent)
            points.set_gl_state('translucent', depth_test=False)
            if paper:
                line.set_gl_state('translucent', depth_test=False)
            self.panels.append((key, x0, y0, limits, points, line))
        scene.visuals.Text(xLabel, pos=(width / 2, height - 32), color='#ccdbe8', parent=parent)

    def update(self, profile, title, reference=None):
        xMin, xMax = self.xlim
        x = profile['x']
        inRange = (x >= xMin) & (x <= xMax)
        self.title.text = title
        labels = []
        for key, x0, y0, limits, points, referenceLine in self.panels:
            visible = inRange & np.isfinite(profile[key])
            values = profile[key][visible]
            lo, hi = limits or (np.inf, -np.inf)
            if len(values):
                lo, hi = min(lo, values.min()), max(hi, values.max())
            if reference is not None:
                ref = reference[key]
                lo, hi = min(lo, ref.min()), max(hi, ref.max())
            if lo > hi:
                lo, hi = -1., 1.
            midpoint = (hi + lo) / 2
            halfSpan = max(abs(midpoint) * .01, 1e-12)
            if hi - lo < 2 * halfSpan:
                lo, hi = midpoint - halfSpan, midpoint + halfSpan
            labels.extend(f'{value:.3g}' for value in np.linspace(lo, hi, len(self._tickFractions)))

            def coordinates(abscissa, ordinate):
                return np.column_stack((x0 + 347 * (abscissa - xMin) / (xMax - xMin),
                                         y0 + 128 * (hi - ordinate) / (hi - lo))).astype('f')

            points.visible = bool(len(values))
            if points.visible:
                points.set_data(coordinates(x[visible], values), face_color='#59dfce',
                                edge_width=0, edge_color='#59dfce', size=4)
            referenceLine.visible = reference is not None
            if reference is not None:
                referenceLine.set_data(pos=coordinates(reference['x'], ref))

        self.ticks.text = labels

    def show(self):
        self._canvas.show()
        self._canvas.app.process_events()

    def export(self, path, *, dpi=150, background=False, **kwargs):
        from PIL import Image
        from warpSPHPlotting.backends.asyncExport import submitImageWrite

        image = Image.fromarray(self._canvas.render())
        kwargs['dpi'] = (dpi, dpi)
        if background:
            submitImageWrite(image, path, kwargs)
        else:
            image.save(path, **kwargs)

    def close(self):
        self._canvas.close()
