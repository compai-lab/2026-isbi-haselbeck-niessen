# CPD undersampling masks

`cpd_mask_160x128_10norm_R=<R>_2wait_R=<Rw>.mat`: complementary Poisson-disc (CPD) masks on the
phantom's 160 × 128 (ky, kz) grid, one per TI. The 10 inversion TIs are undersampled at `R`
and the 2 wait TIs at `Rw`. Each TI fully samples a small centre (at R = 22: 6 × 6 points for an
inversion TI, 24 × 24 for a wait TI) and a variable-density Poisson-disc pattern elsewhere. The
patterns of the inversion TIs are complementary: at R = 22 they share 5 % of their points, and
together they sample the central 16 × 16 completely. Each file holds one variable, `M`, a
(ky, kz, TI) = (160, 128, 12) uint8 array. `inr_demo.data.load_cpd_mask` reads it; `load_volume(mask=R)` picks a file by its `R`.

The masks were generated with Evan Levine's MATLAB CPD code (`genVDCPD`), which is not part of
this repository:

E. Levine, B. Daniel, S. Vasanawala, B. Hargreaves, M. Saranathan. 3D Cartesian MRI with
compressed sensing and variable view sharing using complementary Poisson-disc sampling.
*Magn. Reson. Med.* 77(5):1774-1785, 2017.
