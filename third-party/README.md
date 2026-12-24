# Install BRSHMEM

BRSHMEM is the BR2XX counterpart of NVSHMEM and ships with the BIRENSUPA SDK; no separate installation is needed.

## Installation procedure

1. Install the BIRENSUPA SDK package.
2. Set `BRSHMEM_DIR` to the SDK’s `deepep/brshmem_ext` directory.

   ```bash
   export BRSHMEM_DIR=/usr/local/birensupa/sdk/latest/deepep/brshmem_ext
   ```

## Verification

- Check that the following command displays BRSHMEM details.

  ```bash
  brshmem-info -a
  ```
