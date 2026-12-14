import os
import sys
import django

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "core.settings")
django.setup()

from django.contrib.auth.models import User
from api.evaluation import evaluate


def main():
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        user_id = int(arg) if arg.isdigit() else User.objects.get(username=arg).id
    else:
        user_id = 3

    evaluate(user_id=user_id)


if __name__ == "__main__":
    main()