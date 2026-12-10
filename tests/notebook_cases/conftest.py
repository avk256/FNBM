import pytest
import torch

@pytest.fixture(scope="session",autouse=True)
def numerical_threads():
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)
