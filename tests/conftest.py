def pytest_configure(config):
    config.addinivalue_line("markers", "server: needs the llama.cpp server (run by ./run.sh smoke)")
