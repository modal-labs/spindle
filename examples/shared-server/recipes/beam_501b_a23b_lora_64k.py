from spindle.configs.beam_501b_a23b_lora_64k import Config as Parent


class Config(Parent):
    name = "prod-beam-501b-a23b-lora-64k"
    overrides = {
        "platform.frontend": "prod",
        "platform.url_label": "prod",
        "platform.requires_proxy_auth": True,
        "platform.modal.environment": "spindle",
        "platform.modal.exclude_reserved_capacity": True,
        "trainer_max_instances": 4,
    }


config = Config()
