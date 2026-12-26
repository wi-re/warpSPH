"""SPMHD family names, default presets and discovery descriptions."""

FAMILIES = {
    'spmhdShockTube': ('mshk1', 'Brio–Wu, Ryu–Jones and Tóth MHD shock tubes (1D).'),
    'spmhdBrioWu2d': ('mshk1-2d', 'Brio–Wu MHD shock tube with fixed boundary strips (2D).'),
    'spmhdAlfven': ('mstable', 'Oblique circularly polarized Alfvén wave (2D).'),
    'spmhdEquilibrium': ('eq1-ordered-f6', 'Ordered and perturbed magnetic equilibria (2D).'),
    'spmhdOhmic': ('ohmic32-low', 'Force-free Ohmic decay of a rotating magnetic mode (2D).'),
    'spmhdOrszagTang': ('morstang', 'Orszag–Tang MHD vortex (2D).'),
    'spmhdRotor': ('mrotor', 'Dense MHD rotor in a uniform magnetic field (2D).'),
    'spmhdBlast': ('blast64', 'Pressure-driven blast in a uniform magnetic field (2D).'),
    'spmhdCurrentSheet': ('sheet64', 'Periodic double current sheet (2D).'),
    'spmhdCurrentLoop': ('jadvect', 'Weak magnetic loop advected through a periodic domain (2D).'),
    'spmhdLayer': ('kh64', 'Magnetized Kelvin–Helmholtz shear layers (2D).'),
    'spmhdContact': ('contact64', 'Pressure-balanced magnetic contact (2D).'),
    'spmhdPhantomWave': ('alfven22', 'Phantom Alfvén and fast and slow magnetosonic waves (3D).'),
    'spmhdSeed': ('seed16', 'Seeded longitudinal divergence and cleaning (3D).'),
}
