def test_imports():
    import src.config

    assert src.config.settings is not None
