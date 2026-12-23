# Methods, elements and versions

| Id | Rule | Held by |
|---|---|---|
| R-METHOD-1 | A method states everything about itself in one settings object on its class. | `tabarena/method/settings.py::MethodSettings` |
| R-METHOD-2 | Settings resolve in this order, lowest first: the defaults, the class, the `pipe.` keys of a config, a study override. | `tabarena/method/settings.py::settings_of` |
| R-METHOD-3 | A study override is an ablation under its own name and never replaces the headline entry of the method. | `tabarena/store/layout.py::study_arena` |
| R-METHOD-4 | An element is seeded by its seed argument alone, cannot tell which task it runs on, and has parameters that are constants or functions of size. | `tabarena/pipeline/checks.py::check_validation_splitter` |
| R-METHOD-5 | A system is a method that tunes, selects and ensembles inside one budget. It runs through `run_item` and writes the same record as a model. | `tabarena/method/system.py::SystemMethod` |
| R-METHOD-6 | A registered system of the legacy interface runs on the v0.2 path through one bridge. | `tabarena/systems/_method.py::system_method` |
| R-METHOD-7 | A method that does not take sample weights has the fit side of each inner fold resampled by them. | `tabarena/pipeline/elements/weighting.py::PassOrResample` |
| R-METHOD-8 | An entry with an element that is not the one of the config carries a tag that names it (`validation: holdout`), read from its records, and `refit` when one refit predicted the test rows. An ensembled entry has the tags of its members. | `tabarena/pipeline/pipeline.py::departures` |
| R-METHOD-9 | A registered system is handed the task's own scorer as an option. Using it is the system's choice, and it reports what it optimised. | `tabarena/systems/_method.py::RegisteredSystem` |
| R-METHOD-10 | A method declares each Hub repository it reads with a commit. `prepare` fetches the declared commits into the run mirror, and items read them with the Hub offline. | `tabarena/method/weights.py::HubWeights` |
| R-METHOD-11 | Every registry model and registered system that fetches weights declares their commit, and the commit holds every declared file. | `tests/tabarena/models/test_hub_weights.py::test_a_model_or_system_that_fetches_weights_declares_their_commit` |
| R-METHOD-12 | A library that keeps checkpoints outside the Hub cache is declared with the environment variable that names its folder (`folder_env`), which it reads at load time. | `tabarena/method/weights.py::folder_environment` |
| R-METHOD-13 | What a method declares about its computation is frozen per version in the `frozen.json` of its folder, and every record states the version. A declaration that differs from the last entry fails a test until a new version is frozen with a note, and an entry is never edited; a change in the code alone is frozen by hand (`--code-change`). | `tabarena/method/history.py::stale` |
| R-METHOD-14 | A model class states pipeline elements of its own as data (`pipeline_elements`); the others are the defaults. A sampler that draws within the container's rows leaves the feature steps fitted on those rows, so every method reads the same cache entries. | `tabarena/method/settings.py::declared_pipeline` |
| R-METHOD-15 | A pipeline element states the dataset subset it acts on (`acts_on`, a key of the subset catalog), and a test shows that it changes nothing outside that subset. The scope of an entrant follows from it (R-ARENA-17). | `tabarena/contexts/tabarena_v0pt2/arena/dataset_subsets.py::DATASET_SUBSETS` |
