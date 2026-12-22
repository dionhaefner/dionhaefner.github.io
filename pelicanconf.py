#!/usr/bin/env python
# -*- coding: utf-8 -*- #

from pelican_jupyter import markup as nb_markup

THEME = "maxwell"

AUTHOR = "Dion Häfner"
SITENAME = "Dion Häfner"
SITEURL = ""
SITESUBTITLE = "Science, software, simulation"

PATH = "content"

TIMEZONE = "Europe/Stockholm"

OUTPUT_SOURCES = True
OUTPUT_SOURCES_EXTENSION = ".source"

DEFAULT_LANG = "en"
LOCALE = ["en_US.utf8", "en_US", "usa"]

TYPOGRIFY = True
TYPOGRIFY_IGNORE_TAGS = ["style", "script", "title", "code", "pre"]

FORMATTED_FIELDS = ["summary", "_summary"]

ARTICLE_URL = "{date:%Y}/{date:%m}/{slug}/"
ARTICLE_SAVE_AS = "{date:%Y}/{date:%m}/{slug}/index.html"

DISPLAY_CATEGORIES_ON_MENU = False
DISPLAY_PAGES_ON_MENU = True

DEFAULT_PAGINATION = 20

# Remove unused templates
DIRECT_TEMPLATES = ['index']

# Feed generation is usually not desired when developing
FEED_ALL_ATOM = None
CATEGORY_FEED_ATOM = None
TRANSLATION_FEED_ATOM = None
AUTHOR_FEED_ATOM = None
AUTHOR_FEED_RSS = None


MARKDOWN = {
    'extension_configs': {
        'markdown.extensions.codehilite': {'css_class': 'highlight'},
        'markdown.extensions.extra': {},
        'markdown.extensions.meta': {},
        'markdown.extensions.toc': {
            'marker': '[TOC]',
            'permalink': True,
            'permalink_class': 'anchor-link',
            'title': 'Contents',
            'baselevel': 2,
        },
    },
    'output_format': 'html5',
}

#
# https://github.com/danielfrg/pelican-ipynb
#
MARKUP = ("md", "ipynb")
PLUGIN_PATHS = ["./plugins"]
PLUGINS = ["related_posts", "render_math", nb_markup]

IGNORE_FILES = [".ipynb_checkpoints"]

IPYNB_EXPORT_TEMPLATE = "base"
IPYNB_SKIP_CSS = True

#
# Maxwell theme
#

import os
JINJA_FILTERS = {"basename": os.path.basename}
MAXWELL_ABOUT_PAGE = "introduction.md"
MAXWELL_ABOUT_IMAGE = "images/logo-bright.png"
MAXWELL_ABOUT_IMAGE_DARK = "images/logo-dark.png"

MAXWELL_SINGLEAUTHOR = True

if MAXWELL_SINGLEAUTHOR:
    AUTHOR_SAVE_AS = ""

MAXWELL_SITE_DESCRIPTION = "I'm a physicist and R&D lead at Pasteur Labs, working out when differentiable and learned simulation pays off. This is where I post stuff sometimes."
MAXWELL_COPYRIGHT = "&copy; Dion Häfner 2016&ndash;Inf"

# Metadata
MAXWELL_META_IMAGE = "images/logo-bright.png"
MAXWELL_TWITTER_CARD_TAG = "dionhaefner"

# Static files
STATIC_PATHS = ["images", "downloads", "extra/robots.txt", "extra/README"]
EXTRA_PATH_METADATA = {
    "extra/robots.txt": {"path": "robots.txt"},
    "extra/README": {"path": "README.md"}
}

# Posts published elsewhere, listed alongside the blog on the homepage
EXTERNAL_ARTICLES = [
    {
        "date": "2026-10-25",
        "title": "Fast, GPU-native differentiable physics and beyond with Tesseract",
        "url": "https://docs.pasteurlabs.ai/projects/tesseract-core/latest/blog/2026-10-25-gpu-native-interop/",
        "source": "Tesseract blog",
        "featured": True,
    },
    {
        "date": "2026-07-09",
        "title": "Differentiable Fortran with LFortran and Enzyme",
        "url": "https://docs.pasteurlabs.ai/projects/tesseract-core/latest/blog/2026-07-09-enzyme-lfortran-autodiff/",
        "source": "Tesseract blog",
    },
    {
        "date": "2025-06-30",
        "title": "New demo: Pipeline-level autodiff with Tesseracts",
        "url": "https://docs.pasteurlabs.ai/projects/tesseract-core/latest/blog/2025-06-30-pipeline-autodiff/",
        "source": "Tesseract blog",
    },
]

# Comments
MAXWELL_UTTERANCES_REPO = "dionhaefner/blog-comments"
