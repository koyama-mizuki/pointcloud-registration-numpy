FROM python:3.12-slim

RUN pip install --no-cache-dir poetry
RUN poetry config virtualenvs.create false

WORKDIR /code
COPY pyproject.toml poetry.lock /code/
RUN poetry install --no-root

COPY . /code/
ENV PYTHONPATH=/code

CMD ["python", "scripts/run_registration.py"]
