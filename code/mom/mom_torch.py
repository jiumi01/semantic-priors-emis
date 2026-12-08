"""GPU port of the MoM forward operator.

complex64 on the device is fast enough that batching is unnecessary: one
4096x4096 complex solve is about 66 ms, so a 6000-sample dataset costs
minutes. Complex128 stays available for reference checks.
"""

import numpy as np
import torch


class MoM2DTorch:
    def __init__(self, mom, device="cuda", dtype=torch.complex64):
        self.mom = mom
        self.dev = torch.device(device)
        self.dt = dtype
        np_dt = np.complex64 if dtype == torch.complex64 else np.complex128
        self.G = torch.from_numpy(mom.G.astype(np_dt)).to(self.dev)
        self.Einc = torch.from_numpy(mom.Einc.astype(np_dt)).to(self.dev)
        self.Gr = torch.from_numpy(mom.Gr.astype(np_dt)).to(self.dev)
        self.eye = torch.eye(mom.Np, dtype=dtype, device=self.dev)
        self.Np = mom.Np
        self.n_tx, self.n_rx = mom.n_tx, mom.n_rx
        self.buf = torch.empty(mom.Np, mom.Np, dtype=dtype, device=self.dev)

    def scattered_field(self, chi, return_total=False):
        """chi: (Np,) complex tensor or numpy array. Returns Es (n_tx, n_rx)."""
        if not torch.is_tensor(chi):
            chi = torch.as_tensor(chi)
        chi = chi.to(device=self.dev, dtype=self.dt).reshape(-1)
        A = self.buf.copy_(self.eye)
        A.sub_(self.G * chi[None, :])
        Et = torch.linalg.solve(A, self.Einc)
        Es = (self.Gr * chi[None, :]) @ Et
        Es = Es.transpose(0, 1).contiguous()
        if return_total:
            return Es.cpu().numpy(), Et.cpu().numpy()
        return Es.cpu().numpy()

    def scattered_field_batch(self, chis, return_total=False):
        """chis: (B, Np) tensor/array. Returns (B, n_tx, n_rx) complex64 numpy."""
        B = len(chis)
        out = np.empty((B, self.n_tx, self.n_rx), dtype=np.complex64)
        tot = np.empty((B, self.n_tx, self.Np), dtype=np.complex64) if return_total else None
        for i in range(B):
            if return_total:
                es, et = self.scattered_field(chis[i], return_total=True)
                tot[i] = et.T
            else:
                es = self.scattered_field(chis[i])
            out[i] = es if isinstance(es, np.ndarray) else np.asarray(es)
        if return_total:
            return out, tot
        return out
