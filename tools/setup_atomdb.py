#!/usr/bin/env python
"""Install AtomDB 3.0.9 CIE data without interactive prompts.

Run with tools/.venv-atomdb/bin/python. Data go to $ATOMDB or ~/atomdb.
Telemetry is disabled; non-equilibrium tables are not downloaded.
An existing different AtomDB version is replaced at that location.
"""
import os
import sys
import time

ATOMDB_VERSION = "3.0.9"

adbroot = os.environ.get("ATOMDB") or os.path.expanduser("~/atomdb")
os.environ["ATOMDB"] = adbroot
os.makedirs(adbroot, exist_ok=True)

# Write the userdata file BEFORE importing pyatomdb: the package's __init__ prompts
# interactively when $ATOMDB/userdata is missing.
userdata = os.path.join(adbroot, "userdata")
if not os.path.exists(userdata):
    with open(userdata, "w") as fh:
        fh.write("USERID = 00000000\n")
        fh.write("LASTVERSIONCHECK = %f\n" % time.time())
    print("wrote %s (anonymous USERID, telemetry off)" % userdata)

import pyatomdb  # noqa: E402  (must follow the $ATOMDB / userdata setup above)

version_file = os.path.join(adbroot, "VERSION")
if os.path.exists(version_file):
    have = open(version_file).read().strip()
    if have == ATOMDB_VERSION:
        print("AtomDB v%s already installed in %s -- nothing to do." % (have, adbroot))
        sys.exit(0)
    print("Found AtomDB v%s in %s; installing v%s over it." % (have, adbroot, ATOMDB_VERSION))

pyatomdb.util.download_atomdb_emissivity_files(adbroot, "00000000", ATOMDB_VERSION)
print("\nAtomDB v%s installed under %s" % (ATOMDB_VERSION, adbroot))
print("Contents:", sorted(os.listdir(adbroot))[:40])
