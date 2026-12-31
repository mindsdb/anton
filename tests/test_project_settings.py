"""Whether the database or the mail server a project's settings name is on this
computer: a migration, a framework's own write and its mail ask only when it isn't."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from anton.core.tools.run_command import command_cell
from anton.core.utils.write_check import CellWrites, find_cell_writes


def _run(command: str, files: dict[str, str], project: Path) -> CellWrites:
    for name, text in files.items():
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return find_cell_writes(
        code=command_cell(command=command, cwd=None, timeout_s=60), earlier=(), snapshots=(), swaps=True, scope="outside",
        project_root=project, guarded=True)


MANAGE = "import os\nos.environ.setdefault('DJANGO_SETTINGS_MODULE', 'site_.settings')\n"
SQLITE = "DATABASES = {'default': {'ENGINE': 'django.db.backends.sqlite3', 'NAME': 'x'}}\n"
REMOTE = "DATABASES = {'default': {'ENGINE': 'django.db.backends.postgresql', 'HOST': 'db.example.com'}}\n"
FROM_ENV = "import os\nDATABASES = {'default': {'ENGINE': 'django.db.backends.postgresql', 'HOST': os.environ.get('DB_HOST', 'localhost')}}\n"
SEED = """from app.models import W
class Command:
    def handle(self, *a, **k):
        W.objects.create(a=1)
"""
REMIND = """from django.core.mail import send_mail
class Command:
    def handle(self, *a, **k):
        send_mail('a', 'b', 'c', ['d'])
"""
TELL = """from django.core.mail import EmailMessage
class Command:
    def handle(self, *a, **k):
        note = EmailMessage('a', 'b', 'c', ['d'])
        note.send()
"""
SIGNAL = """from django.core.mail import EmailMessage
class Command:
    def handle(self, *a, **k):
        note = EmailMessage('a', 'b', 'c', ['d'])
        print(note.message())
"""


@pytest.mark.parametrize(("files", "command", "held"), [
    ({"manage.py": MANAGE, "site_/settings.py": REMOTE}, "django-admin migrate --settings=site_.settings", True),
    ({"Makefile": "migrate:\n\tpython manage.py migrate\n", "manage.py": MANAGE, "site_/settings.py": REMOTE}, "make migrate", True),
    ({"manage.py": MANAGE, "site_/settings.py": SQLITE}, "python manage.py migrate", False),
    ({"manage.py": MANAGE, "site_/settings.py": REMOTE}, "python manage.py migrate --noinput", True),
    ({"manage.py": MANAGE, "site_/settings.py": REMOTE}, "python manage.py migrate --plan", False),
    ({"manage.py": MANAGE, "site_/settings.py": FROM_ENV}, "python manage.py flush", False),
    ({"manage.py": MANAGE, "site_/settings.py": FROM_ENV}, "DB_HOST=db.example.com python manage.py flush", True),
    ({"manage.py": MANAGE, "site_/settings.py": SQLITE, "site_/staging.py": "from .settings import *\n" + REMOTE}, "DJANGO_SETTINGS_MODULE=site_.staging python manage.py migrate", True),
    ({"manage.py": MANAGE, "site_/settings.py": REMOTE, "app/models.py": "", "app/management/commands/seed.py": SEED}, "python manage.py seed", True),
    ({"manage.py": MANAGE, "site_/settings.py": SQLITE, "app/models.py": "", "app/management/commands/seed.py": SEED}, "python manage.py seed", False),
    ({"manage.py": MANAGE, "site_/settings.py": REMOTE, "app/models.py": ""}, "python manage.py shell -c 'from app.models import W; W.objects.all().delete()'", True),
    ({"manage.py": MANAGE, "site_/settings.py": REMOTE, "app/models.py": ""}, "python manage.py shell -c 'from app.models import W; print(W.objects.count())'", False),
    ({"manage.py": MANAGE, "site_/settings.py": "EMAIL_HOST='smtp.example.com'\n" + SQLITE, "app/management/commands/remind.py": REMIND}, "python manage.py remind", True),
    ({"manage.py": MANAGE, "site_/settings.py": "EMAIL_BACKEND='django.core.mail.backends.console.EmailBackend'\n" + SQLITE, "app/management/commands/remind.py": REMIND}, "python manage.py remind", False),
    ({"manage.py": MANAGE, "site_/settings.py": "EMAIL_HOST='smtp.example.com'\n" + SQLITE, "app/management/commands/tell.py": TELL}, "python manage.py tell", True),
    ({"manage.py": MANAGE, "site_/settings.py": "EMAIL_HOST='localhost'\n" + SQLITE, "app/management/commands/tell.py": TELL}, "python manage.py tell", False),
    ({"manage.py": MANAGE, "site_/settings.py": "EMAIL_HOST='smtp.example.com'\n" + SQLITE, "app/management/commands/signal.py": SIGNAL}, "python manage.py signal", False),
], ids=lambda value: value if isinstance(value, str) else "")
def test_a_django_command_that_writes_is_held_where_its_settings_name_a_remote_server(files: dict[str, str], command: str, held: bool, tmp_path):
    """The settings file the command names, the environment it hands on and the file's own fallback decide."""
    assert _run(command, files, tmp_path).needs_approval() is held


INI = "[alembic]\nscript_location = migrations\nsqlalchemy.url = %s\n"
ENV_PY = """from alembic import context
config = context.config
url = config.get_main_option('sqlalchemy.url')
context.configure(url=url)
"""
URI = "app.config['SQLALCHEMY_DATABASE_URI'] = %s\n"
FROM_ENV_OR_FILE = "import os\n" + URI % "os.environ.get('DATABASE_URL') or 'sqlite:///x.db'"
SAVES = "from app import db, W\ndb.session.add(W())\ndb.session.commit()\n"
MAILS = "from flask_mail import Mail, Message\nmail = Mail()\nmail.send(Message('x'))\n"


@pytest.mark.parametrize(("files", "command", "held"), [
    ({"app.py": URI % "'postgresql://u@db.example.com/x'"}, "python -m flask db upgrade", True),
    ({"app.py": URI % "'postgresql://u@db.example.com/x'"}, "flask --app app db upgrade", True),
    ({"app.py": URI % "'postgresql://u@db.example.com/x'"}, "flask db migrate -m x", False),
    ({"alembic.ini": INI % "postgresql://u@db.example.com/x", "migrations/env.py": ENV_PY}, "python -m alembic upgrade head", True),
    ({"alembic.ini": INI % "postgresql://u@db.example.com/x", "migrations/env.py": ENV_PY}, "alembic upgrade head --sql", False),
    ({"alembic.ini": INI % "sqlite:///x.db", "migrations/env.py": ENV_PY}, "alembic upgrade head", False),
    ({"alembic.ini": INI % "postgresql://u@localhost/x", "migrations/env.py": ENV_PY}, "uv run alembic upgrade head", False),
    ({"alembic.ini": INI % "postgresql://u@db.example.com/x", "migrations/env.py": ENV_PY}, "alembic upgrade head", True),
    ({"alembic.ini": INI % "sqlite:///x.db", "migrations/env.py": ENV_PY + "import os\nconfig.set_main_option('sqlalchemy.url', os.environ['X'])\n"}, "alembic upgrade head", True),
    ({"app.py": FROM_ENV_OR_FILE}, "flask db upgrade", False),
    ({"app.py": FROM_ENV_OR_FILE}, "DATABASE_URL=postgresql://u@db.example.com/x flask db upgrade", True),
    ({"app.py": URI % "'postgresql://u@db.example.com/x'", "s.py": SAVES}, "python s.py", True),
    ({"app.py": URI % "'sqlite:///x.db'", "s.py": SAVES}, "python s.py", False),
    ({"app.py": "app.config['MAIL_SERVER'] = 'smtp.example.com'\n", "s.py": MAILS}, "python s.py", True),
    ({"app.py": "app.config['MAIL_SERVER'] = 'localhost'\n", "s.py": MAILS}, "python s.py", False),
], ids=lambda value: value if isinstance(value, str) else "")
def test_a_flask_or_alembic_write_is_held_where_the_settings_name_a_remote_server(files: dict[str, str], command: str, held: bool, tmp_path):
    """What only prints the SQL or writes a migration file stays free."""
    assert _run(command, files, tmp_path).needs_approval() is held


KNEX = """module.exports = {
  development: { client: 'better-sqlite3', connection: {filename: 'x'} },
  production: { client: 'pg', connection: { host: 'db.example.com' } }
}"""
RAILS = """default: &d
  adapter: postgresql
  host: <%= ENV.fetch('DB_HOST', 'localhost') %>
development:
  <<: *d
  database: x
production:
  <<: *d
  host: db.example.com
"""
SEQUELIZE = '{"development": {"dialect": "postgres", "host": "%s", "dialectOptions": {"ssl": true}}}'
PRISMA = 'datasource db {\n provider = "postgresql"\n url = %s\n}'


@pytest.mark.parametrize(("files", "command", "held"), [
    ({"prisma/schema.prisma": PRISMA % 'env("DATABASE_URL")'}, "npx prisma migrate dev --create-only", False),
    ({"config/database.yml": RAILS}, "bin/rails db:migrate", False),
    ({"config/database.yml": "development:\n  adapter: postgresql\n  database: x\nproduction:\n  adapter: postgresql\n  host: db.example.com\n"}, "RAILS_ENV=production bin/rails db:migrate", True),
    ({"config/database.yml": "development:\n  adapter: postgresql\n  database: x\n"}, "DATABASE_URL=postgresql://u@db.example.com/x bundle exec rails db:migrate", True),
    ({"artisan": "<?php"}, "php artisan migrate --force", True),
    ({"artisan": "<?php"}, "php artisan migrate --pretend", False),
    ({"artisan": "<?php"}, "DB_HOST=127.0.0.1 php artisan migrate", False),
    ({"config/config.json": SEQUELIZE % "127.0.0.1"}, "npx sequelize db:migrate", False),
    ({"config/config.json": SEQUELIZE % "db.example.com"}, "npx sequelize db:migrate", True),
    ({"knexfile.js": KNEX}, "npx knex migrate:latest", False),
    ({"knexfile.js": KNEX}, "NODE_ENV=production npx knex migrate:latest", True),
    ({"drizzle.config.ts": "export default { dialect: 'sqlite', dbCredentials: { url: 'x.db' } }"}, "npx drizzle-kit push", False),
    ({"drizzle.config.ts": "export default { dialect: 'postgresql', dbCredentials: { url: process.env.DATABASE_URL! } }"}, "npx drizzle-kit push", True),
    ({"prisma/schema.prisma": PRISMA % '"postgresql://u@localhost:5432/x"'}, "npx prisma migrate dev", False),
    ({"prisma/schema.prisma": PRISMA % 'env("DATABASE_URL")'}, "npx prisma migrate dev", True),
    ({"prisma/schema.prisma": PRISMA % '"postgresql://u@db:5432/x"', "docker-compose.yml": "services:\n  db:\n    image: postgres\n"}, "npx prisma migrate dev", False),
], ids=lambda value: value if isinstance(value, str) else "")
def test_another_tools_migration_is_held_where_its_settings_name_a_remote_server(files: dict[str, str], command: str, held: bool, tmp_path):
    """An environment the command names picks the settings, and a container of the project's own counts as here."""
    assert _run(command, files, tmp_path).needs_approval() is held


# ── Settings that a later line or another file changes ─────────────────────

HERE = "DATABASES = {'default': {'ENGINE': 'django.db.backends.postgresql', 'HOST': 'localhost'}}\n"
TAKES_LOCAL = "try:\n    from .local_settings import *\nexcept ImportError:\n    pass\n"


@pytest.mark.parametrize(("files", "command", "held"), [
    ({"site_/settings.py": SQLITE + "from .local_settings import *\n", "site_/local_settings.py": REMOTE}, "python manage.py migrate", True),
    ({"site_/settings.py": SQLITE + TAKES_LOCAL, "site_/local_settings.py": REMOTE}, "python manage.py migrate", True),
    ({"site_/settings.py": REMOTE + TAKES_LOCAL, "site_/local_settings.py": HERE}, "python manage.py migrate", False),
    ({"site_/settings.py": TAKES_LOCAL + SQLITE, "site_/local_settings.py": REMOTE}, "python manage.py migrate", False),
    ({"site_/settings.py": SQLITE + TAKES_LOCAL}, "python manage.py migrate", False),
    ({"site_/settings.py": SQLITE + "if LIVE:\n    " + REMOTE}, "python manage.py migrate", True),
    ({"site_/settings.py": SQLITE + REMOTE}, "python manage.py migrate", True),
    ({"site_/settings.py": REMOTE + SQLITE}, "python manage.py migrate", False),
    ({"site_/settings.py": SQLITE + "DATABASES['default'].update(dj_database_url.parse('postgres://u@db.example.com/x'))\n"}, "python manage.py migrate", True),
    ({"site_/settings.py": SQLITE + "DATABASES['default'].update(dj_database_url.parse('postgres://u@localhost/x'))\n"}, "python manage.py migrate", False),
    ({"site_/settings.py": HERE + "DATABASES['default'].update(HOST='db.example.com')\n"}, "python manage.py migrate", True),
    ({"site_/settings.py": HERE + "DATABASES['default'].update({'CONN_MAX_AGE': 5})\n"}, "python manage.py migrate", False),
    ({"site_/settings.py": HERE + "DATABASES.update({'default': {'HOST': 'db.example.com'}})\n"}, "python manage.py migrate", True),
    ({"site_/settings.py": SQLITE, "site_/prod.py": "from .settings import *\n" + REMOTE}, "python manage.py migrate --settings site_.prod", True),
    ({"site_/settings.py": REMOTE, "site_/dev.py": "from .settings import *\n" + SQLITE}, "python manage.py migrate --settings site_.dev", False),
    ({"site_/settings.py": "from dotenv import load_dotenv\nload_dotenv()\n" + FROM_ENV}, "python manage.py migrate", True),
    ({"site_/settings.py": "from dotenv import load_dotenv\nload_dotenv()\n" + FROM_ENV}, "DB_HOST=localhost python manage.py migrate", False),
    ({"site_/settings.py": FROM_ENV}, "python manage.py migrate", False),
], ids=lambda value: value if isinstance(value, str) else "")
def test_the_databases_are_those_django_ends_up_with(files: dict[str, str], command: str, held: bool, tmp_path):
    """A later line replaces what an earlier one says, one under an `if` may, and a settings file that loads a `.env`
    may be told of a server the check can't see."""
    assert _run(command, {"manage.py": MANAGE, **files}, tmp_path).needs_approval() is held


TEMPLATE = "driver://user:pass@localhost/dbname"
ENV_READS_THE_FILE = """from logging.config import fileConfig
from sqlalchemy import engine_from_config
from sqlalchemy.engine import Connection
from alembic import context
from app.models import Base
config = context.config
url = config.get_main_option("sqlalchemy.url")
engine = engine_from_config(config.get_section(config.config_ini_section, {}), prefix="sqlalchemy.")
context.configure(connection=engine.connect(), target_metadata=Base.metadata)
"""
ENV_IMPORTS_AN_ENGINE = """from alembic import context
from app.db import engine
with engine.connect() as c:
    context.configure(connection=c)
"""
ENV_ASKS_THE_APP = """from sqlalchemy import engine_from_config
from alembic import context
from app.config import get_url
configuration = context.config.get_section(context.config.config_ini_section)
configuration['sqlalchemy.url'] = get_url()
context.configure(connection=engine_from_config(configuration).connect())
"""


@pytest.mark.parametrize(("address", "env_py", "db_py", "held"), [
    (TEMPLATE, ENV_IMPORTS_AN_ENGINE, "engine = create_engine('postgresql://u@db.example.com/app')\n", True),
    (TEMPLATE, ENV_IMPORTS_AN_ENGINE, "URL = 'sqlite:///x.db'\nengine = create_engine(URL)\n", False),
    ("sqlite:///x.db", ENV_IMPORTS_AN_ENGINE, "engine = create_engine('postgresql://u@db.example.com/app')\n", True),
    ("sqlite:///x.db", ENV_IMPORTS_AN_ENGINE, "engine = make()\n", True),
    ("postgresql://localhost/x", ENV_ASKS_THE_APP, "", True),
    ("postgresql://localhost/x", "from alembic import context\nfrom app.db import connect\ncontext.configure(connection=connect())\n", "", True),
    (TEMPLATE, ENV_READS_THE_FILE, "", True),
    ("postgresql://localhost/x", ENV_READS_THE_FILE, "", False),
    ("postgresql://db.example.com/x", ENV_READS_THE_FILE, "", True),
])
def test_alembic_changes_the_database_its_env_py_connects_to(address: str, env_py: str, db_py: str, held: bool, tmp_path):
    """The address `alembic init` writes in `alembic.ini` is no server, and the file's own counts only where `env.py` takes it."""
    files = {"alembic.ini": f"[alembic]\nscript_location = %(here)s/alembic\nsqlalchemy.url = {address}\n", "alembic/env.py": env_py, "app/db.py": db_py}
    assert _run("alembic upgrade head", files, tmp_path).needs_approval() is held


# ── More frameworks ───────────────────────────────────────────────────────

ELSEWHERE = {
    "config/database.yml": "development:\n  adapter: postgresql\n  host: db.example.com\n",
    "appsettings.json": '{"ConnectionStrings": {"Default": "Server=db.example.com,1433;Database=a"}}',
    "config/dev.exs": 'config :app, App.Repo,\n  hostname: "db.example.com",\n  database: "a"\n',
}


@pytest.mark.parametrize(("changes", "looks"), [
    ("rails db:prepare", "rails db:version"), ("bin/rails db:migrate:up VERSION=1", "bin/rails db:migrate:status"),
    ("bundle exec rails db:migrate:redo", "bundle exec rails db:schema:dump"), ("rails db:seed:replant", "rails db:abort_if_pending_migrations"),
    ("rails db:truncate_all", "rails test"), ("rails data:migrate", "rails data:migrate:status"),
    ("dotnet ef database update", "dotnet ef migrations add X"), ("dotnet-ef database drop", "dotnet build"),
    ("mix ecto.migrate", "mix ecto.gen.migration add_x"), ("mix ecto.reset", "mix ecto.migrations"),
    ("php bin/console doctrine:migrations:migrate", "php bin/console doctrine:migrations:status"),
    ("symfony console doctrine:schema:update --force", "symfony console doctrine:schema:update --dump-sql"),
])
def test_only_the_commands_that_change_a_remote_database_are_held(changes: str, looks: str, tmp_path):
    assert _run(changes, ELSEWHERE, tmp_path).needs_approval()
    assert not _run(looks, ELSEWHERE, tmp_path).needs_approval()


@pytest.mark.parametrize(("files", "command", "held"), [
    ({"config/database.yml": "development:\n  adapter: postgresql\n  host: localhost\n"}, "rails db:prepare", False),
    ({"config/database.yml": RAILS}, "DB_HOST=db.example.com rails db:migrate", True),
    ({"config/database.yml": RAILS}, "DB_HOST=127.0.0.1 rails db:migrate", False),
    ({**ELSEWHERE, "appsettings.Development.json": '{"ConnectionStrings": {"Default": "Server=(localdb)\\\\mssqllocaldb;Database=a"}}'},
     "dotnet ef database update", False),
    ({"appsettings.json": '{"ConnectionStrings": {"Default": "Server=(localdb)\\\\mssqllocaldb;Database=a", "B": "Data Source=app.db"}}'},
     "dotnet ef database update", False),
    (ELSEWHERE, "dotnet ef database update --connection 'Host=localhost;Database=a'", False),
    ({}, "dotnet ef database update", True),
    ({"config/dev.exs": 'config :app, App.Repo,\n  hostname: "localhost"\nconfig :app, Web, url: [host: "app.example.com"]\n'}, "mix ecto.migrate", False),
    ({"config/dev.exs": 'config :app, App.Repo,\n  hostname: "localhost"\n', "config/prod.exs": 'config :app, App.Repo,\n  url: url\n'},
     "MIX_ENV=prod mix ecto.migrate", True),
    ({}, "DATABASE_URL=postgresql://localhost/x php bin/console doctrine:migrations:migrate", False),
], ids=lambda value: value if isinstance(value, str) else "")
def test_a_migration_follows_the_server_its_projects_settings_name(files: dict[str, str], command: str, held: bool, tmp_path):
    assert _run(command, files, tmp_path).needs_approval() is held


def test_a_long_settings_file_takes_no_longer_than_its_length(tmp_path):
    text = "development:\n  adapter: postgresql\n  host: db.example.com\n  password: '" + "<%" * 40_000 + "'\n"
    start = time.process_time()
    assert _run("rails db:migrate", {"config/database.yml": text}, tmp_path).needs_approval()
    assert time.process_time() - start < 1
