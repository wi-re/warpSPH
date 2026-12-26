"""VisPy profile panels shared by the normal and reference case renderers."""

import os

import numpy as np


class VispyProfiles:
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
        self.panels = []
        for index, (key, label, limits) in enumerate(panels):
            row, col = divmod(index, columns)
            x0, y0 = 103 + 460 * col, 88 + 191 * row
            scene.visuals.Text(label, pos=(x0, y0 - 19), anchor_x='left',
                               color='white', parent=parent)
            ticks = []
            for fraction in (0., .5, 1.):
                y = y0 + 128 * (1 - fraction)
                scene.visuals.Line(pos=np.array([[x0, y], [x0 + 347, y]], dtype='f'),
                                   color='#405467', parent=parent)
                ticks.append(scene.visuals.Text('', pos=(x0 - 10, y), anchor_x='right',
                                                color='#ccdbe8', parent=parent))
            points = scene.visuals.Markers(parent=parent)
            line = scene.visuals.Line(color='#ffbc70' if paper else '#e0e8ef',
                                      width=2 if paper else 1, parent=parent)
            points.set_gl_state('translucent', depth_test=False)
            if paper:
                line.set_gl_state('translucent', depth_test=False)
            self.panels.append((key, x0, y0, limits, ticks, points, line))
            for fraction in (0., .5, 1.):
                x = xlim[0] + fraction * (xlim[1] - xlim[0])
                scene.visuals.Text(f'{x:g}', pos=(x0 + 347 * fraction, y0 + 146),
                                   color='#ccdbe8', parent=parent)
        scene.visuals.Text(xLabel, pos=(width / 2, height - 32), color='#ccdbe8', parent=parent)

    def update(self, profile, title, reference=None):
        xMin, xMax = self.xlim
        x = profile['x']
        inRange = (x >= xMin) & (x <= xMax)
        self.title.text = title
        for key, x0, y0, limits, ticks, points, referenceLine in self.panels:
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
            for tick, value in zip(ticks, np.linspace(lo, hi, len(ticks)), strict=True):
                tick.text = f'{value:.3g}'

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
