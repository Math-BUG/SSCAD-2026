# Third-party notices

This document records the provenance of the independent DBSCAN implementation
under `cluster_ufv/cuml_based/`.

The implementation was designed after a read-only study of RAPIDS cuML and
selected RAFT, cuVS and RMM primitives. No complete upstream repository is
vendored here, and the implementation intentionally avoids a build-time or
runtime dependency on cuML, RAFT, cuVS or RMM. The installed cuML package is
used only as a correctness/performance baseline by tests and benchmarks.

This inventory describes technical provenance; it is not legal advice.

## License scope

The independently written implementation and supporting material under
`cluster_ufv/cuml_based/` are distributed under the Apache License 2.0; see
`LICENSE` in this directory. That license declaration does not relicense the
inherited experimental implementation at
`cluster_ufv/dbscan_multi_baixo_nivel.cu`. The source repository did not
declare a license for that file, so it remains separately identified as
source/reference material and is not claimed here as Apache-licensed code.

## Initial source repository

The SSCAD 2026 working tree was initialized from
[`Math-BUG/INF-494`](https://github.com/Math-BUG/INF-494) at commit
[`910b52d79bf450dfb8e7979ae0e9a5ee9edec8b7`](https://github.com/Math-BUG/INF-494/commit/910b52d79bf450dfb8e7979ae0e9a5ee9edec8b7).
That repository is retained as the source upstream; it is not the name of the
current project. Existing source-origin history remains available in Git.

## RAPIDS cuML

- Project: RAPIDS cuML
- Repository: <https://github.com/rapidsai/cuml>
- Source snapshot: [`6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db`](https://github.com/rapidsai/cuml/commit/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db)
- Declared version at that snapshot: `26.10.00`
- License: Apache License 2.0
- Upstream license: <https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/LICENSE>
- Upstream copyright notices: the audited C++ files state
  `Copyright (c) NVIDIA CORPORATION`; the Python binding states
  `NVIDIA CORPORATION & AFFILIATES`. Exact year ranges remain visible in the
  linked source files.

Audited sources:

- [`cpp/include/cuml/cluster/dbscan.hpp`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/include/cuml/cluster/dbscan.hpp)
- [`cpp/src/dbscan/dbscan.cu`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/dbscan.cu)
- [`cpp/src/dbscan/dbscan.cuh`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/dbscan.cuh)
- [`cpp/src/dbscan/runner.cuh`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/runner.cuh)
- [`cpp/src/dbscan/vertexdeg/`](https://github.com/rapidsai/cuml/tree/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/vertexdeg)
- [`cpp/src/dbscan/corepoints/`](https://github.com/rapidsai/cuml/tree/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/corepoints)
- [`cpp/src/dbscan/adjgraph/`](https://github.com/rapidsai/cuml/tree/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/adjgraph)
- [`cpp/src/dbscan/mergelabels/`](https://github.com/rapidsai/cuml/tree/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/mergelabels)
- [`python/cuml/cuml/cluster/dbscan.pyx`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/python/cuml/cuml/cluster/dbscan.pyx)

### Relationship to local files

The local files use original project code and are not verbatim copies of the
audited cuML files. They retain the following ideas, contracts or invariants
and make the listed changes:

| Local component | Upstream reference | Nature of use and modifications |
|---|---|---|
| `include/dbscan_common.cuh`, `include/dbscan_multi.cuh`, `include/internal.cuh` | Public API and runner contracts above | New API for runtime-sized `eps`/`minPts` vectors, one GPU, `float32` and `int32`; no `raft::handle_t` or cuML class extension. |
| `include/workspace.cuh` | `dbscan.cuh::compute_batch_size`, `dbscanFitImpl`, and `runner.cuh` workspace partition | Independent checked-size/RAII allocation using CUDA Runtime instead of `rmm::device_uvector`; accounts for multiparameter buffers. |
| `include/parameter_grid.cuh` | Single `eps`/`min_pts` API semantics | New runtime-generic sorting, validation and original-order mapping; no fixed parameter cardinality. |
| `src/neighborhood.cu`, `src/neighborhood_tiled.cu` | `vertexdeg/algo.cuh`, `adjgraph/algo.cuh` and the cuVS primitive below | Independent brute-force L2-squared backends. The direct path is the scalar-row reference; the tiled path independently uses row-owning warps and shared-memory tiles. Both share each distance across sorted epsilon values and store CSR at maximum epsilon plus `edge_level`; neither links cuVS/RAFT/RMM. |
| `src/core_points.cu` | `corepoints/compute.cuh::CorePoints::compute` | Replaces one boolean mask with runtime-sized `core_limit` over sorted `minPts`; preserves inclusive `degree >= minPts`. |
| `include/union_find.cuh`, `src/connected_components.cu` | cuML call to `raft::sparse::weak_cc_batched` | Independent atomic Union-Find per configuration/block; replaces RAFT weak connected components and inter-batch label merging. |
| `src/border_assignment.cu` | Core-filter semantics in RAFT `weak_cc_batched` and cuML merge | New explicit border pass. Border points may adopt a canonical neighboring core root but never connect core components; points without a core neighbor become `-1`. |
| Orchestration, CLI and validation sources under `cluster_ufv/cuml_based/` | `dbscanFitImpl`, `Dbscan::run`, Python `DBSCAN.fit` | New project-specific orchestration and I/O. Calls to `cuml.cluster.DBSCAN` are confined to test/baseline code. |

If a future change copies upstream source text or makes a close translation,
the modified file must additionally retain the applicable upstream copyright
and SPDX header, state prominently that it was modified, cite its exact source
path and commit, and update this table.

## RAPIDS cuVS

- Project: RAPIDS cuVS
- Repository: <https://github.com/rapidsai/cuvs>
- Compatible source inspected: tag `v26.10.00a`, commit
  [`c9adf11994abd573771e1f92c83afcc65bc2f326`](https://github.com/rapidsai/cuvs/commit/c9adf11994abd573771e1f92c83afcc65bc2f326)
- License: Apache License 2.0
- Copyright notice in the inspected epsilon-neighborhood files:
  `Copyright (c) 2025-2026, NVIDIA CORPORATION.`

Inspected files:

- [`cpp/include/cuvs/neighbors/epsilon_neighborhood.hpp`](https://github.com/rapidsai/cuvs/blob/c9adf11994abd573771e1f92c83afcc65bc2f326/cpp/include/cuvs/neighbors/epsilon_neighborhood.hpp)
- [`cpp/src/neighbors/epsilon_neighborhood.cu`](https://github.com/rapidsai/cuvs/blob/c9adf11994abd573771e1f92c83afcc65bc2f326/cpp/src/neighbors/epsilon_neighborhood.cu)
- [`cpp/src/neighbors/detail/epsilon_neighborhood.cuh`](https://github.com/rapidsai/cuvs/blob/c9adf11994abd573771e1f92c83afcc65bc2f326/cpp/src/neighbors/detail/epsilon_neighborhood.cuh)

The local neighborhood code preserves the externally visible L2-squared,
inclusive-threshold and degree semantics. Its tiled backend was designed
independently around row-owning warps, ballots and a padded shared-memory
transpose; it does not copy the cuVS contractions/kernel implementation and
does not link cuVS.

## RAPIDS RAFT

- Project: RAPIDS RAFT
- Repository: <https://github.com/rapidsai/raft>
- Compatible source inspected: tag `v26.10.00a`, commit
  [`05685494ec6df45732dfc5fa11363b4965f682c8`](https://github.com/rapidsai/raft/commit/05685494ec6df45732dfc5fa11363b4965f682c8)
- License: Apache License 2.0
- Inspected files carry NVIDIA copyright notices and
  `SPDX-License-Identifier: Apache-2.0`.

Inspected primitives:

- [`raft::sparse::weak_cc_batched`](https://github.com/rapidsai/raft/blob/05685494ec6df45732dfc5fa11363b4965f682c8/cpp/include/raft/sparse/csr.hpp)
- [`weak_cc_label_device`](https://github.com/rapidsai/raft/blob/05685494ec6df45732dfc5fa11363b4965f682c8/cpp/include/raft/sparse/detail/csr.cuh)
- [`raft::label::merge_labels`](https://github.com/rapidsai/raft/blob/05685494ec6df45732dfc5fa11363b4965f682c8/cpp/include/raft/label/merge_labels.cuh)
- [`merge_labels` implementation](https://github.com/rapidsai/raft/blob/05685494ec6df45732dfc5fa11363b4965f682c8/cpp/include/raft/label/detail/merge_labels.cuh)
- [`raft::sparse::convert::adj_to_csr`](https://github.com/rapidsai/raft/blob/05685494ec6df45732dfc5fa11363b4965f682c8/cpp/include/raft/sparse/convert/csr.cuh)
- [`adj_to_csr_kernel`](https://github.com/rapidsai/raft/blob/05685494ec6df45732dfc5fa11363b4965f682c8/cpp/include/raft/sparse/convert/detail/adj_to_csr.cuh)

These files were used to understand graph semantics and batching. The local
implementation replaces them with CUB scan, project-owned CSR construction,
atomic Union-Find and an explicit border pass; RAFT source is not vendored or
linked.

## RAPIDS RMM

- Project: RAPIDS RMM
- Repository: <https://github.com/rapidsai/rmm>
- Compatible source inspected: tag `v26.10.00a`, commit
  [`f91e13da83bb43bacc47b3b469dc2e5f1d384f4f`](https://github.com/rapidsai/rmm/commit/f91e13da83bb43bacc47b3b469dc2e5f1d384f4f)
- License: Apache License 2.0
- Inspected file:
  [`cpp/include/rmm/device_uvector.hpp`](https://github.com/rapidsai/rmm/blob/f91e13da83bb43bacc47b3b469dc2e5f1d384f4f/cpp/include/rmm/device_uvector.hpp)

RMM was inspected to identify the allocation/container behavior used by cuML.
The local implementation uses its own CUDA Runtime RAII buffers; RMM source is
not copied, vendored or linked.

## Dependency snapshot caveat

The cuML snapshot declares `26.10.*` package compatibility for cuVS, RAFT and
RMM, but does not pin their source SHAs literally in the audited dependency
files. The three commits above are matching-version inspection snapshots, not
a claim about the exact transitive commits in every cuML 26.10 build.

## Apache License, Version 2.0

The following license text is included once for the Apache-2.0 works identified
above.

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "{}"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```
