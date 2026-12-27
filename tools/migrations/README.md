# Migration

`config_v1_to_v2.py` converts a single-model v1 server config (`"server"` naming the model, `"engine"` its flags) into the v2
shape with `"models"`, which the server reads ([configuration](../../docs/configuration/models.md)). The old file
is only read: it prints the new one, or writes it to a new file with `-o`.

```sh
python3 tools/migrations/config_v1_to_v2.py config_v1.json -o moengine_config.json
```
