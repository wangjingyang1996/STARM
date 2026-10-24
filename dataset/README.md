# External data

The GitHub source release does not include the large normalized ERA5 and static
Zarr stores. Provision those artifacts separately and set `paths.era5_zarr` and
`paths.static_zarr` in `configs/config.yaml`.

The metadata files in `dataset/metadata/` describe the expected channel order
and normalization contract. They must match the external input-data release and
checkpoint.
