import os

# Running the suite should not spray desktop notifications at whoever is at the
# keyboard, so switch them off for every test.
os.environ.setdefault("A2T_NO_NOTIFY", "1")
