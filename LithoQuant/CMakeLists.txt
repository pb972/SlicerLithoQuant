set(MODULE_NAME LithoQuant)
set(MODULE_PYTHON_SCRIPTS
  LithoQuant.py
  lqcore/__init__.py
  lqcore/activity.py
  lqcore/density.py
  lqcore/diameter.py
  lqcore/dicom_flow.py
  lqcore/export.py
  lqcore/frozen8/__init__.py
  lqcore/frozen8/cli.py
  lqcore/frozen8/engine.py
  lqcore/frozen8/grid.py
  lqcore/frozen8/io.py
  lqcore/language.py
  lqcore/patient.py
  lqcore/phases.py
  lqcore/review.py
  lqcore/scene3d.py
  lqcore/study_import.py
  lqcore/ukm.py
  lqcore/ukm_panel.py
)
slicerMacroBuildScriptedModule(
  NAME ${MODULE_NAME}
  SCRIPTS ${MODULE_PYTHON_SCRIPTS}
  RESOURCES Resources/Icons/LithoQuant.png lqcore/english.json
  WITH_GENERIC_TESTS
)
