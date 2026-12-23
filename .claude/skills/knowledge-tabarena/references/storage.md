# Results and studies

| Id | Rule | Held by |
|---|---|---|
| R-STORE-1 | Every upload goes to a new prefix with its own upload id, and no key is written twice. | `tabarena/store/r2.py::put_if_absent` |
| R-STORE-2 | A prefix with a manifest is a complete upload, and the manifest is written last. | `tabarena/store/r2.py::upload` |
| R-STORE-3 | A reader checks what it reads against the hashes of the manifest. | `tabarena/store/result_store.py::mismatches` |
| R-STORE-4 | The bucket lock, the two tokens and the delete alert are settings of the R2 bucket. They are decided and not yet applied to the real bucket. | `tabarena/store/r2.py::lock_rules` |
| R-STORE-5 | A folder can stand for the bucket under the same write-once rule, so a run is checked and evaluated in a folder before anything is uploaded. | `tabarena/store/folder.py::folder_bucket` |
| R-STORE-6 | A record counts when it is of the dataset build the release holds and its scores are under the release's scorer. Any other record is no record of its planned item. | `tabarena/store/source.py::for_release` |
| R-STORE-7 | A study is a plan that departs from the arena: other settings of a method, another budget policy, a seed replicate other than 0. Its results are stored under its name and never as the live upload of the method. | `tabarena/store/layout.py::study_arena` |
| R-STORE-8 | A study the arena names carries its change and the subset it runs on, so a plan needs the name alone. A task on which the change changes nothing is not planned. | `tabarena/contexts/tabarena_v0pt2/studies.py::STUDY_PLANS` |
| R-STORE-9 | A study may name its own limits, splits, config count and a sample of the test side, the same rows for every method. The leaderboard predicts every test row, and no evaluation mixes records that scored other rows of a split. | `tabarena/contexts/tabarena_v0pt2/studies.py::StudyPlan` |
| R-STORE-10 | Shipping into a run store leaves alone what the store holds, so launches with one mirror into one run are safe next to each other. | `tabflow/ship.py::ship` |
| R-STORE-11 | A run mirror is filled for one batch (`tabflow prepare`), and a launch refuses a mirror that lacks a task or declared weights of its items. | `tabarena/run/item.py::mirror_lacks` |
| R-STORE-12 | An upload writes the reference file (labels and role columns) of every split of its results that the bucket lacks, because tuned and ensembled entries score against them. | `tabarena/store/r2.py::upload_split_references` |
| R-STORE-13 | A private Hugging Face bucket can stand for the bucket (`--hub`), with the write-once rule kept by the client. `pull` copies what a leaderboard needs into a folder, and R2 stays the store of record. | `tabarena/store/hub.py::HubBucket` |
| R-STORE-14 | Calibration and the decision rule a read applies are fitted once per record, when the results are packed, and stored in the upload under a key of the elements. A read with other elements fits them into its own cache and changes no upload. | `tabarena/store/post_hoc.py::post_key` |
| R-STORE-15 | `data_checked` in the pointer of a method says that an upload matches its records (`verify --mark-checked`). It does not say that anybody reproduced the results. | `tabarena/store/result_store.py::mismatches` |
