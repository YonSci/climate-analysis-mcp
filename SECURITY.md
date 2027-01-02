# Security

**Supported:** the newest version.

**Report a weakness** privately: on the repository page open *Security*, then *Report a vulnerability*. If that button is missing, open an issue that only asks for a private contact, without details.

**How the server is meant to run.** It talks over standard input and output with one assistant on your own computer. It has no login, no separation of users and no encryption, and its tools read and write files with your rights: `add_area` reads the file you name. Do not open it to a network or the internet. With `--http` it accepts connections from the same computer only (127.0.0.1) and refuses requests made in the name of another host; every program on that computer can then use it.

**Keys.** The key of the Copernicus Climate Data Store stays in `.cdsapirc` in your user folder. The program does not copy it into results, logs or reports. Never put it into an issue.
