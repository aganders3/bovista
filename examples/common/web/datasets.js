// OME-Zarr 0.4 is Zarr v2, and 0.5 is v3.
export const DATASETS = {
    pawpawsaurus: {
        name: 'Pawpawsaurus: CT scan of a fossil',
        url: 'https://ome-zarr-scivis.s3.us-east-1.amazonaws.com/v0.5/96x2/pawpawsaurus.ome.zarr',
        zarrVersion: 3,
    },
    beechnut: {
        name: 'Beechnut: CT scan',
        url: 'https://ome-zarr-scivis.s3.us-east-1.amazonaws.com/v0.5/96x2/beechnut.ome.zarr',
        zarrVersion: 3,
    },
    marmoset_neurons: {
        name: 'Marmoset neurons: fluorescence',
        url: 'https://ome-zarr-scivis.s3.us-east-1.amazonaws.com/v0.5/96x2/marmoset_neurons.ome.zarr',
        zarrVersion: 3,
    },
    // These use a small part of the uint16 range, so they're dark until you press Auto.
    exaspim_844958: {
        name: 'Mouse brain: exaSPIM 844958, tile 0',
        url: 'https://aind-open-data.s3.amazonaws.com/exaSPIM_844958_2026-04-13_12-25-27/SPIM.ome.zarr/tile_000000_ch_561.zarr',
        zarrVersion: 2,
    },
    zebrahub_zmns001: {
        name: 'Zebrafish embryo: Zebrahub ZMNS001, 2 channels',
        url: 'https://public.czbiohub.org/royerlab/zebrahub/imaging/multi-view/ZMNS001.ome.zarr',
        zarrVersion: 2,
    },
    idr0062: {
        name: 'HeLa cell in mitosis: idr0062, 2 channels',
        url: 'https://uk1s3.embassy.ebi.ac.uk/idr/zarr/v0.4/idr0062A/6001240.zarr',
        zarrVersion: 2,
    },
};
